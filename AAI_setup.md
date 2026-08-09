# Agentic AI Roadmap — Complete Environment Specification

**Last Updated:** April 12, 2026  
**Current Day:** 30/84 (Week 5 complete)  
**Student:** Anirudh | GitHub: Aniruddhahrid  
**Location:** Chennai, India

---

## System Information
OS: Ubuntu 24.04.4 LTS
Kernel: Linux 6.6.87.2-microsoft-standard-WSL2
Platform: WSL2 on Windows
Architecture: x86_64

---

## Python Environment

### Pyenv Configuration

```bash
# Pyenv manages multiple Python versions
# Location: ~/.pyenv

# Installed versions:
- system (Ubuntu default)
- 3.11.9 (primary, set by .python-version in project root)

# Current active version:
Python 3.11.9

# Set by file:
~/agent_foundations/.python-version
```

### Virtual Environment

```bash
# Location: ~/agent_foundations/.venv
# Created with: python3.11 -m venv .venv
# Activate: source .venv/bin/activate
# Deactivate: deactivate
```

---

## Project Structure
~/agent_foundations/
├── .git/                   # Git repository
├── .venv/                  # Virtual environment (NOT in git)
├── .python-version         # Pyenv local version (3.11.9)
├── .gitignore
├── README.md
├── requirements.txt        # All Python dependencies
├── SETUP.md               # This file
│
├── Week 1 Files:
│   ├── test_setup.py
│   ├── type_hints_practice.py
│   ├── pydantic_practice.py
│   ├── decorators_practice.py
│   ├── async_practice.py
│   ├── first_llm_call.py
│   ├── json_practice.py
│   └── week1_project.py
│
├── Week 2 Files:
│   ├── WEEK1_NOTES.md
│   ├── WEEK2_NOTES.md
│   ├── WEEK2_SUMMARY.md
│   ├── WEEK1_COMPLETE.md
│   └── WEEK2_COMPLETE.md
│
├── Week 3 Files:
│   ├── llm_apis_deep_dive.py
│   ├── prompt_engineering.py
│   ├── structured_outputs.py
│   ├── error_handling.py
│   ├── multi_turn.py
│   ├── streaming.py
│   └── week3_project.py
│
├── Week 4 Files:
│   ├── function_calling.py
│   ├── react_loop.py
│   ├── task_decomposition.py
│   ├── embeddings.py
│   ├── rag_pipeline.py
│   ├── chromadb_demo.py
│   └── week4_project.py
│
├── Week 5 Files:
│   ├── langgraph_intro.py
│   ├── langgraph_nodes_edges.py
│   └── langgraph_state.py
│
├── Directories:
│   ├── src/                # Project structure practice
│   ├── outputs/            # File outputs
│   ├── research_results/   # Research outputs
│   ├── sample_texts/       # Practice files
│   ├── week4_agent_db/     # ChromaDB storage
│   └── chroma_db/          # ChromaDB demo storage

---

## Installed Packages (requirements.txt)
annotated-doc==0.0.4
annotated-types==0.7.0
anyio==4.12.1
attrs==26.1.0
bcrypt==5.0.0
build==1.4.2
certifi==2026.2.25
cffi==2.0.0
charset-normalizer==3.4.5
chromadb==1.5.5
click==8.3.2
cryptography==46.0.5
distro==1.9.0
durationpy==0.10
filelock==3.25.2
flake8==7.3.0
flatbuffers==25.12.19
fsspec==2026.3.0
google-auth==2.49.0
google-genai==1.66.0
googleapis-common-protos==1.74.0
grpcio==1.80.0
h11==0.16.0
hf-xet==1.4.3
httpcore==1.0.9
httplib2==0.31.2
httptools==0.7.1
httpx==0.28.1
huggingface_hub==1.9.0
idna==3.11
importlib_metadata==8.7.1
importlib_resources==6.5.2
jiter==0.13.0
jsonpatch==1.33
jsonpointer==3.1.1
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kubernetes==35.0.0
langchain-core==1.2.27
langgraph==1.1.6
langgraph-checkpoint==4.0.1
langgraph-prebuilt==1.0.9
langgraph-sdk==0.3.13
langsmith==0.7.26
markdown-it-py==4.0.0
mccabe==0.7.0
mdurl==0.1.2
mmh3==5.2.1
mpmath==1.3.0
numpy==2.4.4
oauthlib==3.3.1
onnxruntime==1.24.4
openai==2.29.0
opentelemetry-api==1.40.0
opentelemetry-exporter-otlp-proto-common==1.40.0
opentelemetry-exporter-otlp-proto-grpc==1.40.0
opentelemetry-proto==1.40.0
opentelemetry-sdk==1.40.0
opentelemetry-semantic-conventions==0.61b0
orjson==3.11.8
ormsgpack==1.12.2
overrides==7.7.0
packaging==26.0
protobuf==6.33.6
pyasn1==0.6.2
pyasn1_modules==0.4.2
pybase64==1.4.3
pycodestyle==2.14.0
pycparser==3.0
pydantic==2.12.5
pydantic-settings==2.13.1
pydantic_core==2.41.5
pyflakes==3.4.0
Pygments==2.20.0
pyparsing==3.3.2
PyPika==0.51.1
pyproject_hooks==1.2.0
python-dateutil==2.9.0.post0
python-dotenv==1.2.2
PyYAML==6.0.3
referencing==0.37.0
requests==2.32.5
requests-oauthlib==2.0.0
requests-toolbelt==1.0.0
rich==14.3.3
rpds-py==0.30.0
rsa==4.9.1
shellingham==1.5.4
six==1.17.0
sniffio==1.3.1
sympy==1.14.0
tenacity==9.1.4
tokenizers==0.22.2
tqdm==4.67.3
typer==0.24.1
typing-inspection==0.4.2
typing_extensions==4.15.0
urllib3==2.6.3
uuid_utils==0.14.1
uvicorn==0.43.0
uvloop==0.22.1
watchfiles==1.1.1
websocket-client==1.9.0
websockets==16.0
xxhash==3.6.0
zipp==3.23.0
zstandard==0.25.0

**Key Dependencies:**
- `openai==2.29.0` — Ollama client (OpenAI SDK compatible)
- `pydantic==2.12.5` — Data validation
- `chromadb==1.5.5` — Vector database
- `langgraph==1.1.6` — Agent workflows
- `langchain-core==1.2.27` — LangChain primitives
- `python-dotenv==1.2.2` — Environment variables
- `httpx==0.28.1` — Async HTTP
- `numpy==2.4.4` — Numerical operations

---

## Ollama Configuration

### Installation
```bash
# Ollama runs as a local server on localhost:11434
# Install: curl -fsSL https://ollama.com/install.sh | sh
# Start: ollama serve (usually auto-starts)
# Status: curl http://localhost:11434
```

### Installed Models
NAME                    ID              SIZE      MODIFIED
nomic-embed-text        0a109f422b47    274 MB    Apr 5 2026
qwen2.5:7b             845dbda0ea48    4.7 GB    Apr 3 2026
qwen2.5:14b            7cdf5a0187d5    9.0 GB    Apr 3 2026

**Primary Models:**
- `qwen2.5:7b` — Main chat model (4.7GB, runs on 32GB RAM)
- `nomic-embed-text` — Embedding model for RAG (274MB)
- `qwen2.5:14b` — Backup larger model (not used in roadmap)

**Model Usage:**
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # Dummy key, Ollama doesn't need auth
)

# Chat
response = client.chat.completions.create(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": "Hello"}]
)

# Embeddings
response = client.embeddings.create(
    model="nomic-embed-text",
    input="Text to embed"
)
```

---

## Git Configuration

### Remote Repository
Repository: https://github.com/Aniruddhahrid/agentic-ai-roadmap.git
Protocol: HTTPS (SSH not configured yet)
Branch: main

### Recent Commits
c075e9b (HEAD -> main) DAY 29, 30, and 31: Langgraph intro, agent cycle, and state
1466dcb add langgraph
81e63e8 WEEK4_project
4b4b10f update Requirements.txt
bc435af DAY 26 and 27: RAG and ChromaDB

### Git Workflow

```bash
# Daily push
git add .
git commit -m "day X: description"
git push

# Clone (if recovery needed)
cd ~
git clone https://github.com/Aniruddhahrid/agentic-ai-roadmap.git agent_foundations
cd agent_foundations
pyenv local 3.11.9
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Complete Fresh Setup (New Machine)

### 1. Install System Dependencies

```bash
# Update package list
sudo apt update

# Install build tools (required for pyenv)
sudo apt install -y build-essential libssl-dev zlib1g-dev \
libbz2-dev libreadline-dev libsqlite3-dev curl git \
libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev \
libffi-dev liblzma-dev
```

### 2. Install Pyenv

```bash
# Install pyenv
curl https://pyenv.run | bash

# Add to shell config
echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
echo 'export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(pyenv init -)"' >> ~/.bashrc

# Reload shell
source ~/.bashrc

# Verify
pyenv --version
```

### 3. Install Python 3.11.9

```bash
# Install (takes 5-15 minutes, compiles from source)
pyenv install 3.11.9

# Verify
pyenv versions
# Should show: * 3.11.9 and system
```

### 4. Clone Repository

```bash
cd ~
git clone https://github.com/Aniruddhahrid/agentic-ai-roadmap.git agent_foundations
cd agent_foundations

# Set Python version for this project
pyenv local 3.11.9

# Verify
python --version
# Should show: Python 3.11.9
```

### 5. Create Virtual Environment

```bash
# Create venv
python -m venv .venv

# Activate
source .venv/bin/activate

# Verify (prompt should show (.venv))
which python
# Should show: /home/ani/agent_foundations/.venv/bin/python
```

### 6. Install Dependencies

```bash
# Install all packages from requirements.txt
pip install -r requirements.txt

# Verify key packages
pip list | grep -E "openai|pydantic|chromadb|langgraph"

# Should show:
# chromadb        1.5.5
# langgraph       1.1.6
# openai          2.29.0
# pydantic        2.12.5
```

### 7. Install Ollama

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull models
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# Verify
ollama list
# Should show both models
```

### 8. Verify Setup

```bash
# Test Python imports
python -c "import openai, pydantic, chromadb, langgraph; print('✓ All imports successful')"

# Test Ollama connection
python -c "from openai import OpenAI; c=OpenAI(base_url='http://localhost:11434/v1', api_key='ollama'); r=c.chat.completions.create(model='qwen2.5:7b', messages=[{'role':'user','content':'hi'}]); print('✓ Ollama working:', r.choices[0].message.content[:50])"

# Run a roadmap file
python test_setup.py
# Should show all tests passing
```

---

## Environment Variables

### .env File (Create if needed)

```bash
# Create .env in project root
cd ~/agent_foundations
touch .env

# Add any API keys (not needed for Ollama)
# Example for future use:
# GROQ_API_KEY=your_key_here
# HUNTER_API_KEY=your_key_here
```

**.env is in .gitignore** — never commit API keys

---

## Common Issues & Fixes

### Issue 1: "pyenv: command not found"

```bash
# Reinstall pyenv
curl https://pyenv.run | bash

# Add to bashrc
echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
echo 'export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(pyenv init -)"' >> ~/.bashrc

source ~/.bashrc
```

### Issue 2: "python3-venv not available"

```bash
# Install venv package
sudo apt install python3.11-venv

# Then retry venv creation
python -m venv .venv
```

### Issue 3: "Could not read from remote repository"

```bash
# Use HTTPS instead of SSH
git remote set-url origin https://github.com/Aniruddhahrid/agentic-ai-roadmap.git

# Verify
git remote -v
```

### Issue 4: "Ollama connection refused"

```bash
# Check if Ollama is running
curl http://localhost:11434

# If not running, start it
ollama serve

# In new terminal, test
ollama list
```

### Issue 5: "Module not found" errors

```bash
# Ensure venv is activated
source .venv/bin/activate

# Reinstall packages
pip install -r requirements.txt

# If still issues, recreate venv
deactivate
rm -rf .venv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Issue 6: Accidentally deleted project

```bash
# Clone from GitHub
cd ~
git clone https://github.com/Aniruddhahrid/agentic-ai-roadmap.git agent_foundations
cd agent_foundations

# Recreate environment
pyenv local 3.11.9
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify
python test_setup.py
```

---

## Separate Eagle Project Setup

**IMPORTANT: Eagle is a SEPARATE project from agent_foundations**

```bash
# Create Eagle in its own directory
cd ~
mkdir -p eagle/frontend eagle/backend

# Backend setup
cd eagle/backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn python-dotenv sqlalchemy psycopg2-binary redis httpx

# Frontend setup
cd ../frontend
npm create vite@latest . -- --template react
npm install

# Git setup
cd ~/eagle
git init
echo "# Eagle - Job Seeker Email Intelligence" > README.md
echo -e "node_modules/\n.venv/\n.env\n__pycache__/\n*.pyc" > .gitignore
git add .
git commit -m "initial commit"
git remote add origin https://github.com/Aniruddhahrid/eagle.git
git push -u origin main
```

**Directory Structure:**
~/
├── agent_foundations/    # Roadmap (Python learning)
│   └── .venv/           # Python 3.11.9 venv
│
└── eagle/               # Separate product
├── frontend/        # React + Vite
│   └── node_modules/
└── backend/         # FastAPI
└── .venv/       # Separate Python venv

**NEVER create Vite projects inside agent_foundations/**

---

## Quick Reference Commands

### Daily Workflow

```bash
# Start working on roadmap
cd ~/agent_foundations
source .venv/bin/activate
code .

# Run a file
python filename.py

# End of day
git add .
git commit -m "day X: description"
git push
deactivate
```

### Start Working on Eagle

```bash
# Backend
cd ~/eagle/backend
source .venv/bin/activate
uvicorn app.main:app --reload

# Frontend (new terminal)
cd ~/eagle/frontend
npm run dev
```

### Check Status

```bash
# Python version
python --version

# Installed packages
pip list

# Ollama models
ollama list

# Git status
git status
git log --oneline -5
```

---

## Progress Tracking

**Current Status:**
- **Days Completed:** 31/84
- **Weeks Completed:** 5/12 (Week 5 just finished)
- **Files Created:** 34 Python files
- **Skills Mastered:** Python fundamentals, Git, LLM APIs, agents, RAG, ChromaDB, LangGraph

**Upcoming:**
- **Week 6 (Days 32-38):** MCP + FastAPI
- **Week 7 (Days 39-45):** CrewAI
- **Week 8 (Days 46-52):** Composio
- **Weeks 9-12:** Advanced RAG, deployment, testing

**Eagle Build:**
- **Start Date:** April 12, 2026 (Day 32)
- **Timeline:** 30 min/day + weekends + occasional night sprints
- **Target:** May 5 exam prep starts — backend complete by then

---

## Handoff Notes for New Chats

**When starting a new chat about this project, provide:**

1. **Context:** "I'm working on a 12-week agentic AI roadmap. Currently on Day X."

2. **Setup Info:** "Here's my SETUP.md file: [paste this file]"

3. **Current Goal:** Describe what you're working on (roadmap day or Eagle task)

4. **Repository:** https://github.com/Aniruddhahrid/agentic-ai-roadmap

**For Eagle specifically:**

1. **SDD Location:** "Eagle specs are in Notion: [paste tasks.md or provide page ID]"

2. **Current Task:** "Working on T00X: [description]"

3. **Separate Project:** "Eagle is at ~/eagle, NOT in agent_foundations"

---

## Contact & References

- **Student:** Anirudh
- **GitHub:** https://github.com/Aniruddhahrid
- **Roadmap Repo:** https://github.com/Aniruddhahrid/agentic-ai-roadmap
- **Eagle Repo:** https://github.com/Aniruddhahrid/eagle (once created)
- **Location:** Chennai, India
- **College:** Sairam Engineering College (CS, 1st year)

**Learning Resources:**
- Ollama docs: https://ollama.com/library
- LangGraph docs: https://langchain-ai.github.io/langgraph/
- OpenAI SDK docs: https://platform.openai.com/docs

---

**Last verified:** April 12, 2026  
**Next update:** After major dependency changes or project structure changes