# Development guide

Use PowerShell and uv from the project root. The project selects Python 3.12 and installs the editable package and developer tools in `.venv`. No global Python packages or user-wide Jupyter kernels are needed.

## First checkout

```powershell
git clone --branch feature/advanced-rag https://github.com/rajkay2/NVDA_MultiAgent_AI.git
Set-Location NVDA_MultiAgent_AI
./scripts/initialize-workspace.ps1
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check src tests
```

Skip cloning and changing directories when already in the MAMR repository root. The initialization script reads [the directory manifest](../config/directories.txt) and creates missing folders without replacing existing files. Run it again after changes to the layout. On systems without PowerShell, create each relative path in the manifest under the repository root.

## Start a notebook session

```powershell
uv run --locked jupyter lab
```

Choose the local Python 3 kernel. In VS Code, select `.venv\Scripts\python.exe` as the interpreter and notebook kernel. Start with [Notebook 01](../notebooks/01_Knowledge_Foundation/01_Data_Ingestion.ipynb) and the [offline ingestion guide](ingestion.md).

## Workspace map

| Area | Contents |
|---|---|
| notebooks | Eight learning modules for the 20 planned notebooks |
| src/nvda_ai | Agents, orchestration, RAG, tools, protocols, memory, models, simulations, guardrails, observability and utilities |
| mcp_servers and a2a | Five tool service folders and the optional AMD service |
| data and knowledge_base | Public source files, extracted passages, metadata, ChromaDB and BM25 indexes |
| prompts and config | Role instructions, buyer profiles, scenarios and budget settings |
| evaluation and tests | Reference questions, judges, benchmarks, fixtures and offline checks |
| dashboard and reports | Future Streamlit pages and generated research outputs |
| docs and systemdesign | Research design, setup instructions and diagrams |
| scripts, logs and cache | Initialization, local runtime records, tool responses and checkpoints |

## Dependencies and secrets

Edit `pyproject.toml` for dependency changes. Run `uv lock` and `uv sync --locked`, then refresh the secondary pip export with `uv export --frozen --no-hashes --no-emit-project --output-file requirements.txt`. The export omits the local package. Use `uv.lock` for reproducible development.

Phase 0 includes LangGraph, LangChain, OpenAI integration, SQLite checkpoints, ChromaDB, BM25, PDF parsing, MCP, NumPy, pandas, JupyterLab, pytest and Ruff. Install the cross-encoder model, A2A SDK and Streamlit when their modules begin. No model weights are downloaded by the setup script.

Keep credentials outside version control. Use `.env.example` as a template only when live research begins. Never paste keys into notebook cells. The proposed [budget settings](../config/budget.yaml) default to zero paid spending. Runtime enforcement is planned for the orchestration layer. No API calls are needed for these tests.

Raw and processed data, indexes, generated reports, evaluation results, logs and caches stay local. Git ignores these paths. A synced folder such as OneDrive can still synchronize local files independently of Git.
