#!/usr/bin/env python3
"""
mcp_standalone.py -- the Model Context Protocol (MCP) from scratch. Python stdlib only, no SDK.

RUN
    python mcp_standalone.py demo              # client + server, every wire message printed
    python mcp_standalone.py selftest          # checks that everything below works
    python mcp_standalone.py serve             # be a server on stdin/stdout (a client spawns this)
    python mcp_standalone.py inspect CMD...    # connect to ANY stdio MCP server and list what it offers
                                               #   e.g. inspect python mcp_standalone.py serve

=====================================================================================================
WHAT MCP IS
=====================================================================================================
A standard way for an AI app (the CLIENT / "host") to use tools and data that live in another
program (the SERVER). Without it, every app wires every tool by hand. With it, anyone writes a
server once and any MCP client can use it.

Three things a server can offer ("primitives"):
    tools      actions the MODEL can ask for        (calculate, save_note)    -> tools/list, tools/call
    resources  data the APP can read as context     (a file, a note list)     -> resources/list, resources/read
    prompts    reusable prompt templates            (NOT implemented here; same list/get pattern)

=====================================================================================================
THE WIRE FORMAT: JSON-RPC 2.0, one JSON object per line
=====================================================================================================
Transport "stdio": the client starts the server as a subprocess and talks over its pipes.
    client -> server's stdin       server -> client's stdout       server logs -> stderr ONLY
(Anything non-protocol on the server's stdout corrupts the stream. That is the #1 beginner bug.)

Three message shapes:
    request       {"jsonrpc":"2.0", "id":1, "method":"tools/list", "params":{...}}   expects a reply
    response      {"jsonrpc":"2.0", "id":1, "result":{...}}   OR   {"jsonrpc":"2.0", "id":1, "error":{"code":..,"message":..}}
    notification  {"jsonrpc":"2.0", "method":"notifications/initialized"}            NO id, NEVER answered

The id ties a response to its request. Notifications have no id, so there is nothing to reply to.

LIFECYCLE
    1. client spawns server
    2. client  -> initialize {protocolVersion, capabilities, clientInfo}
       server  -> result     {protocolVersion, capabilities, serverInfo}      (capabilities = what I support)
    3. client  -> notifications/initialized                                   (handshake done)
    4. any number of tools/list, tools/call, resources/list, resources/read, ping
    5. client closes the server's stdin (EOF) -> server exits

TWO KINDS OF FAILURE (people mix these up)
    protocol error  JSON-RPC "error" object: unknown method, malformed request, unknown tool name.
    tool error      a normal "result" with "isError": true: the tool ran (or its arguments were bad) and failed.
                    The MODEL should see these so it can fix its arguments and retry.

TOOL DEFINITIONS
    {"name", "description", "inputSchema": <JSON Schema of the arguments>}
    The model reads name + description + schema to decide when/how to call it. This file BUILDS the schema
    from Python type hints + the docstring, so you write a normal function and get a valid tool.

SECURITY (real, not boilerplate)
    A server's tool descriptions and results end up in the model's context: a malicious or compromised
    server can try prompt injection. Only connect servers you trust, and treat results as data, not orders.
=====================================================================================================
"""
import argparse
import inspect
import json
import queue
import subprocess
import sys
import threading
import time
import typing
from typing import Any, Callable, Literal, Optional

PROTOCOL_VERSION = "2025-06-18"          # the spec revision this file speaks; sent in `initialize`

# JSON-RPC 2.0 standard error codes (the protocol-error kind)
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
RESOURCE_NOT_FOUND = -32002              # MCP-specific


def log(msg: str) -> None:
    """Server-side logging. ALWAYS stderr: stdout is the protocol channel."""
    print(f"[mcp-server] {msg}", file=sys.stderr, flush=True)


# =====================================================================================================
# PART 1: DEFINING TOOLS -- a decorator that turns a normal function into an MCP tool
# =====================================================================================================

TOOLS: dict[str, dict] = {}              # name -> {"fn", "description", "inputSchema"}

_JSON_TYPE = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _schema_for(tp: Any) -> dict:
    """Python type hint -> JSON Schema fragment. Handles str/int/float/bool/list/dict, Optional[X], Literal[...]."""
    origin = typing.get_origin(tp)
    if origin is Literal:                                    # Literal["celsius", "fahrenheit"] -> enum
        values = list(typing.get_args(tp))
        return {"type": _JSON_TYPE[type(values[0])], "enum": values}
    if origin is typing.Union:                               # Optional[X] is Union[X, None]: use X
        non_none = [a for a in typing.get_args(tp) if a is not type(None)]
        return _schema_for(non_none[0])
    return {"type": _JSON_TYPE.get(tp, "string")}


def _arg_docs(doc: Optional[str]) -> dict[str, str]:
    """Pull `name: description` lines out of a Google-style 'Args:' docstring block."""
    out, in_args = {}, False
    for line in (doc or "").splitlines():
        if line.strip() == "Args:":
            in_args = True
        elif in_args and ":" in line and line.startswith(" "):
            name, _, desc = line.strip().partition(":")
            out[name.strip()] = desc.strip()
        elif in_args and line.strip():
            break
    return out


def tool(fn: Callable) -> Callable:
    """Register `fn` as an MCP tool. Description = docstring text before 'Args:'; schema = from type hints.
    A parameter with no default is 'required'. The function itself is returned unchanged."""
    hints = typing.get_type_hints(fn)
    docs = _arg_docs(fn.__doc__)
    props: dict[str, dict] = {}
    required: list[str] = []
    for p in inspect.signature(fn).parameters.values():
        prop = _schema_for(hints.get(p.name, str))
        if p.name in docs:
            prop["description"] = docs[p.name]                # the model reads this to fill the argument correctly
        if p.default is inspect.Parameter.empty:
            required.append(p.name)
        elif p.default is not None:
            prop["default"] = p.default
        props[p.name] = prop
    schema: dict[str, Any] = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    TOOLS[fn.__name__] = {"fn": fn, "description": (fn.__doc__ or "").split("Args:")[0].strip(), "inputSchema": schema}
    return fn


def validate_args(schema: dict, args: dict) -> list[str]:
    """Check arguments against the tool's own schema BEFORE running it. Returns a list of problems.
    Never trust the caller (a model) to send well-formed arguments."""
    problems = []
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            problems.append(f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            problems.append(f"unknown argument '{name}'")
            continue
        want = props[name].get("type")
        ok = {"string": isinstance(value, str),
              "integer": isinstance(value, int) and not isinstance(value, bool),   # bool is an int in Python; JSON says no
              "number": isinstance(value, (int, float)) and not isinstance(value, bool),
              "boolean": isinstance(value, bool), "array": isinstance(value, list),
              "object": isinstance(value, dict)}.get(want, True)
        if not ok:
            problems.append(f"'{name}' must be {want}, got {type(value).__name__}")
        elif "enum" in props[name] and value not in props[name]["enum"]:
            problems.append(f"'{name}' must be one of {props[name]['enum']}")
    return problems


# ---- the demo tools: ordinary Python functions -----------------------------------------------------

NOTES: list[dict] = []                   # server-side state: lives as long as the server process does


@tool
def add(a: float, b: float) -> dict:
    """Add two numbers.

    Args:
        a: first number
        b: second number
    """
    return {"result": a + b}


@tool
def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict:
    """Get the current weather for a city (simulated data).

    Args:
        city: city name, e.g. 'Chennai'
        unit: temperature unit
    """
    celsius, sky = {"Chennai": (32, "humid"), "London": (12, "overcast"), "Tokyo": (22, "clear")}.get(city, (20, "unknown"))
    return {"city": city, "temperature": celsius * 9 / 5 + 32 if unit == "fahrenheit" else celsius, "unit": unit, "sky": sky}


@tool
def save_note(title: str, content: str) -> dict:
    """Save a note on the server. It persists for the life of the server process.

    Args:
        title: short title
        content: note text
    """
    note = {"id": len(NOTES) + 1, "title": title, "content": content}
    NOTES.append(note)
    return {"saved": note}


@tool
def divide(a: float, b: float) -> dict:
    """Divide a by b. (Exists to show what a TOOL error looks like: b = 0 raises.)

    Args:
        a: numerator
        b: denominator
    """
    return {"result": a / b}             # ZeroDivisionError -> becomes {"isError": true}, not a protocol error


# ---- resources: data the APP reads (vs tools, which the MODEL invokes) ------------------------------
# Each resource has a uri (any scheme you like), a name, a mime type, and content produced on read.

def _resources() -> dict[str, tuple[str, str, Callable[[], str]]]:
    """uri -> (name, mimeType, function that produces the text). Called on every request, so it's always fresh."""
    return {
        "demo://about": ("about", "text/plain", lambda: "mcp_standalone.py demo server. Tools: " + ", ".join(TOOLS)),
        "demo://notes": ("notes", "application/json", lambda: json.dumps(NOTES, indent=2)),
    }


# =====================================================================================================
# PART 2: THE SERVER -- turn one incoming message into (at most) one outgoing message
# =====================================================================================================

class RpcError(Exception):
    """Raised by a method handler to produce a JSON-RPC *protocol* error reply."""
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class Server:
    SERVER_INFO = {"name": "mcp-standalone-demo", "version": "1.0.0"}

    def __init__(self) -> None:
        # method name -> handler(params) -> result dict. Adding a capability = adding a row here.
        self.methods: dict[str, Callable[[dict], dict]] = {
            "initialize": self.initialize,
            "ping": lambda params: {},                         # liveness check: empty result
            "tools/list": self.tools_list,
            "tools/call": self.tools_call,
            "resources/list": self.resources_list,
            "resources/read": self.resources_read,
        }

    # ---- the dispatcher: pure function, message in -> reply out (easy to test, no I/O) ---------------
    def handle(self, msg: Any) -> Optional[dict]:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return self._error(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "invalid request")
        if "id" not in msg:
            return None                                        # notification: act on it if needed, NEVER reply
        handler = self.methods.get(msg["method"])
        if handler is None:
            return self._error(msg["id"], METHOD_NOT_FOUND, f"method not found: {msg['method']}")
        try:
            return {"jsonrpc": "2.0", "id": msg["id"], "result": handler(msg.get("params") or {})}
        except RpcError as e:                                  # a deliberate protocol error
            return self._error(msg["id"], e.code, e.message)
        except Exception as e:                                 # a bug in a handler must not kill the server
            return self._error(msg["id"], INTERNAL_ERROR, f"{type(e).__name__}: {e}")

    @staticmethod
    def _error(rid: Any, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}

    # ---- the I/O loop: read a line, parse, handle, write a line --------------------------------------
    def serve(self, inp, out) -> None:
        log("ready")
        for line in inp:                                       # blocks until the client sends a line; ends on EOF
            if not line.strip():
                continue
            try:
                reply = self.handle(json.loads(line))
            except json.JSONDecodeError:
                reply = self._error(None, PARSE_ERROR, "parse error")
            if reply is not None:
                out.write(json.dumps(reply) + "\n")
                out.flush()                                    # without flush the client waits forever
        log("stdin closed, exiting")

    # ---- method handlers -------------------------------------------------------------------------------
    def initialize(self, params: dict) -> dict:
        """Handshake. The client says who it is; we say what we can do. `capabilities` is a promise:
        only advertise what you implement, because clients skip methods you didn't advertise."""
        log(f"client connected: {params.get('clientInfo')}")
        return {"protocolVersion": PROTOCOL_VERSION, "serverInfo": self.SERVER_INFO,
                "capabilities": {"tools": {"listChanged": False}, "resources": {}}}

    def tools_list(self, params: dict) -> dict:
        return {"tools": [{"name": n, "description": t["description"], "inputSchema": t["inputSchema"]}
                          for n, t in TOOLS.items()]}

    def tools_call(self, params: dict) -> dict:
        name, args = params.get("name"), params.get("arguments") or {}
        spec = TOOLS.get(name) if isinstance(name, str) else None
        if spec is None or not isinstance(args, dict):
            raise RpcError(INVALID_PARAMS, f"unknown tool or bad arguments: {name!r}")   # protocol error
        problems = validate_args(spec["inputSchema"], args)
        if problems:                                           # tool error: model-visible, so it can fix and retry
            return self._tool_result({"error": "invalid arguments", "details": problems}, is_error=True)
        try:
            return self._tool_result(spec["fn"](**args), is_error=False)
        except Exception as e:                                 # the tool itself failed: still a normal result
            return self._tool_result({"error": f"{type(e).__name__}: {e}"}, is_error=True)

    @staticmethod
    def _tool_result(value: Any, is_error: bool) -> dict:
        """Tool output is a LIST of content blocks (text, image, ...). We always send one text block of JSON."""
        return {"content": [{"type": "text", "text": json.dumps(value)}], "isError": is_error}

    def resources_list(self, params: dict) -> dict:
        return {"resources": [{"uri": u, "name": n, "mimeType": m} for u, (n, m, _) in _resources().items()]}

    def resources_read(self, params: dict) -> dict:
        uri = params.get("uri", "")
        entry = _resources().get(uri)
        if entry is None:
            raise RpcError(RESOURCE_NOT_FOUND, f"resource not found: {uri}")
        return {"contents": [{"uri": uri, "mimeType": entry[1], "text": entry[2]()}]}


# =====================================================================================================
# PART 3: THE CLIENT -- spawn a server, handshake, call it
# =====================================================================================================

class MCPError(Exception):
    """Protocol or transport failure (server error reply, crash, closed pipe)."""

class MCPTimeout(MCPError):
    """The server did not answer in time."""


class Client:
    """Why a reader THREAD + QUEUE: reading a pipe blocks forever if the server hangs. A background thread
    pushes lines into a queue, so the main thread can wait with a timeout instead.
    Why a LOCK: one pipe carries one conversation; two threads interleaving requests would mix up replies."""

    def __init__(self, argv: list[str], timeout: float = 15.0, trace: bool = False):
        self.argv, self.timeout, self.trace = argv, timeout, trace
        self.proc: Optional[subprocess.Popen] = None
        self.server_info: dict = {}
        self.capabilities: dict = {}
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._lock = threading.Lock()
        self._next_id = 0

    def __enter__(self) -> "Client":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> None:
        # stderr is NOT piped: the server's logs show up in our terminal, and an unread stderr pipe can't fill up and deadlock it
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1)
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        try:
            result = self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                                 "clientInfo": {"name": "mcp_standalone_client", "version": "1.0.0"}})
            self.server_info, self.capabilities = result.get("serverInfo", {}), result.get("capabilities", {})
            self.notify("notifications/initialized")           # step 3 of the lifecycle: "I'm ready"
        except Exception:
            self.close()
            raise

    def _pump(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:                               # type: ignore[union-attr]
            self._q.put(line)
        self._q.put(None)                                      # None = EOF = server process ended

    def _send(self, msg: dict) -> None:
        if self.trace:
            print(f"  --> {json.dumps(msg)}")
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")      # type: ignore[union-attr]
            self.proc.stdin.flush()                            # type: ignore[union-attr]
        except (OSError, ValueError, AttributeError) as e:
            raise MCPError(f"server is not running ({type(e).__name__})") from e

    def notify(self, method: str, params: Optional[dict] = None) -> None:
        """Fire-and-forget: no id, no reply expected."""
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params:
            msg["params"] = params
        self._send(msg)

    def request(self, method: str, params: Optional[dict] = None) -> dict:
        """Send a request, wait for the reply with the SAME id, return its `result` (or raise)."""
        with self._lock:
            self._next_id += 1
            rid = self._next_id
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    line = self._q.get(timeout=max(deadline - time.monotonic(), 0.001))
                except queue.Empty:
                    raise MCPTimeout(f"{method}: no reply within {self.timeout:.0f}s") from None
                if line is None:
                    raise MCPError(f"{method}: server closed the connection")
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue                                   # stray non-protocol output: ignore
                if self.trace:
                    print(f"  <-- {line.strip()}")
                if not isinstance(msg, dict):
                    continue
                if "method" in msg:                            # the SERVER is asking us something (or notifying us)
                    if "id" in msg:                            # a request we don't support: answer, don't hang it
                        self._send({"jsonrpc": "2.0", "id": msg["id"],
                                    "error": {"code": METHOD_NOT_FOUND, "message": "client does not support this"}})
                    continue
                if msg.get("id") != rid:
                    continue                                   # a late reply to an earlier, timed-out request
                if "error" in msg:
                    e = msg["error"]
                    raise MCPError(f"{method}: [{e.get('code')}] {e.get('message')}")
                return msg.get("result", {})

    # ---- convenience wrappers: one per protocol method ----------------------------------------------------
    def _paged(self, method: str, key: str) -> list[dict]:
        """Lists may be paginated: reply carries `nextCursor`; send it back as `cursor` until it's absent."""
        items, cursor = [], None
        while True:
            res = self.request(method, {"cursor": cursor} if cursor else {})
            items += res.get(key, [])
            cursor = res.get("nextCursor")
            if not cursor:
                return items

    def list_tools(self) -> list[dict]:
        return self._paged("tools/list", "tools")

    def call_tool(self, name: str, arguments: Optional[dict] = None) -> dict:
        """Returns {"isError": bool, "data": <parsed JSON or raw text>}. A tool failure is NOT an exception here:
        in an agent you feed it back to the model as an observation."""
        res = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        text = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        try:
            data: Any = json.loads(text)
        except json.JSONDecodeError:
            data = text
        return {"isError": bool(res.get("isError")), "data": data}

    def list_resources(self) -> list[dict]:
        return self._paged("resources/list", "resources")

    def read_resource(self, uri: str) -> str:
        res = self.request("resources/read", {"uri": uri})
        return "\n".join(c.get("text", "") for c in res.get("contents", []))

    def ping(self) -> None:
        self.request("ping")

    def close(self) -> None:
        """Shutdown = close the server's stdin. A well-behaved stdio server exits on EOF; kill only if it doesn't."""
        if not self.proc:
            return
        try:
            self.proc.stdin.close()                            # type: ignore[union-attr]
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        self.proc = None


# =====================================================================================================
# PART 4: DEMO, INSPECTOR, SELFTEST, CLI
# =====================================================================================================

SELF_SERVER = [sys.executable, str(__import__("pathlib").Path(__file__).resolve()), "serve"]


def demo() -> int:
    """Everything, in lifecycle order, with every wire message printed (--> client sends, <-- server replies)."""
    with Client(SELF_SERVER, trace=True) as c:
        print(f"\nconnected to {c.server_info}, capabilities {list(c.capabilities)}\n")
        print("== discover tools ==");                  tools = c.list_tools()
        print(f"\n   -> {[t['name'] for t in tools]}\n")
        print("== call a tool ==");                     print(f"\n   -> {c.call_tool('add', {'a': 2, 'b': 3.5})}\n")
        print("== enum argument ==");                   print(f"\n   -> {c.call_tool('get_weather', {'city': 'Tokyo', 'unit': 'fahrenheit'})}\n")
        print("== tool error: bad arguments (model can fix + retry) ==")
        print(f"\n   -> {c.call_tool('add', {'a': 'two'})}\n")
        print("== tool error: the tool itself raised ==")
        print(f"\n   -> {c.call_tool('divide', {'a': 1, 'b': 0})}\n")
        print("== server-side state, then read it back as a RESOURCE ==")
        c.call_tool("save_note", {"title": "hi", "content": "stored in the server process"})
        print(f"\n   -> {c.read_resource('demo://notes')}\n")
        print("== protocol error: unknown tool (a JSON-RPC error, so the client raises) ==")
        try:
            c.call_tool("nope")
        except MCPError as e:
            print(f"\n   -> MCPError: {e}\n")
    return 0


def inspect_server(argv: list[str]) -> int:
    """Connect to ANY stdio MCP server (not just this file) and print what it offers."""
    with Client(argv, trace=False, timeout=30) as c:
        print(f"server: {c.server_info}\ncapabilities: {c.capabilities}")
        for t in c.list_tools():
            print(f"\n tool {t['name']}\n   {t.get('description', '')[:120]}\n   schema: {json.dumps(t.get('inputSchema'))[:200]}")
        if "resources" in c.capabilities:
            for r in c.list_resources():
                print(f"\n resource {r['uri']}  ({r.get('mimeType', '?')})")
    return 0


def selftest() -> int:
    results: list[bool] = []

    def check(name: str, cond: bool) -> None:
        print(("PASS  " if cond else "FAIL  ") + name)
        results.append(bool(cond))

    def rpc(i: int, method: str, params: Optional[dict] = None) -> dict:
        return {"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}

    # -- the server's brain, no processes involved --
    s = Server()
    check("schema built from type hints + docstring",
          TOOLS["get_weather"]["inputSchema"]["required"] == ["city"]
          and TOOLS["get_weather"]["inputSchema"]["properties"]["unit"]["enum"] == ["celsius", "fahrenheit"]
          and TOOLS["add"]["inputSchema"]["properties"]["a"]["description"] == "first number")
    check("initialize returns version + capabilities", s.handle(rpc(1, "initialize"))["result"]["protocolVersion"] == PROTOCOL_VERSION)
    check("notification is never answered", s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None)
    check("id 0 is a request, not a notification", s.handle(rpc(0, "ping")) == {"jsonrpc": "2.0", "id": 0, "result": {}})
    check("unknown method -> -32601", s.handle(rpc(2, "nope"))["error"]["code"] == METHOD_NOT_FOUND)
    check("garbage -> -32600", s.handle({"id": 3})["error"]["code"] == INVALID_REQUEST)
    check("unknown tool -> protocol error -32602", s.handle(rpc(4, "tools/call", {"name": "nope"}))["error"]["code"] == INVALID_PARAMS)
    bad = s.handle(rpc(5, "tools/call", {"name": "add", "arguments": {"a": True}}))["result"]
    check("bad args -> isError result listing the problems",
          bad["isError"] and "missing required argument 'b'" in bad["content"][0]["text"] and "'a' must be number" in bad["content"][0]["text"])
    check("enum violation caught", s.handle(rpc(6, "tools/call", {"name": "get_weather", "arguments": {"city": "x", "unit": "kelvin"}}))["result"]["isError"])
    boom = s.handle(rpc(7, "tools/call", {"name": "divide", "arguments": {"a": 1, "b": 0}}))["result"]
    check("tool exception -> isError result, server survives", boom["isError"] and "ZeroDivisionError" in boom["content"][0]["text"])
    check("unknown resource -> -32002", s.handle(rpc(8, "resources/read", {"uri": "demo://nope"}))["error"]["code"] == RESOURCE_NOT_FOUND)

    # -- the real thing: a subprocess over actual pipes --
    with Client(SELF_SERVER, timeout=30) as c:
        check("handshake over real stdio", c.server_info.get("name") == "mcp-standalone-demo" and "tools" in c.capabilities)
        check("tools/list over the wire", {"add", "get_weather", "save_note", "divide"} <= {t["name"] for t in c.list_tools()})
        check("tools/call over the wire", c.call_tool("add", {"a": 2, "b": 3}) == {"isError": False, "data": {"result": 5}})
        check("tool error is returned, not raised", c.call_tool("divide", {"a": 1, "b": 0})["isError"])
        c.call_tool("save_note", {"title": "t", "content": "kept by the server"})
        check("server keeps state; resource reflects it", "kept by the server" in c.read_resource("demo://notes"))
        try:
            c.call_tool("nope")
            raised = False
        except MCPError:
            raised = True
        check("protocol error raises MCPError", raised)
        c.ping()
        check("still alive after errors (ping)", True)
        proc = c.proc
    check("closing stdin made the server exit", proc.poll() is not None)

    # -- timeout: a 'server' that never answers --
    try:
        with Client([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1):
            hung = False
    except MCPTimeout:
        hung = True
    check("silent server -> MCPTimeout (no hang)", hung)
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="MCP from scratch (stdlib only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve", help="run as an MCP server on stdin/stdout")
    sub.add_parser("demo", help="client + server with every wire message printed")
    sub.add_parser("selftest", help="run the checks")
    p = sub.add_parser("inspect", help="list tools/resources of any stdio MCP server")
    p.add_argument("server_cmd", nargs=argparse.REMAINDER, help="the server command, e.g. python mcp_standalone.py serve")
    args = ap.parse_args()

    if args.cmd == "serve":
        real_stdout = sys.stdout
        sys.stdout = sys.stderr            # any stray print() now goes to stderr and can't corrupt the protocol stream
        Server().serve(sys.stdin, real_stdout)
        return 0
    if args.cmd == "demo":
        return demo()
    if args.cmd == "selftest":
        return selftest()
    return inspect_server(args.server_cmd)


if __name__ == "__main__":
    sys.exit(main())