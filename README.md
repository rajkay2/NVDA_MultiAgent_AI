# NVIDIA’s position in the AI economy

How competitive would Google, AMD and Arm-based systems need to be on product capability, price and available volume to shift AI workloads away from NVIDIA?

This project will compare single-agent research with parallel company specialists and a full competitive simulation. An OCI procurement example illustrates how migration costs, supply limits and an NVIDIA counteroffer can change the buyer’s decision.

**Status** — Phase 0. The [development environment](docs/getting_started.md) and directory structure are ready. The [project design](docs/Project3-Design.md) covers the research questions, LangGraph workflow, MCP tools, optional A2A integration, cost controls and evaluation plan. Numerical examples are hypothetical.

## Start here

From the repository root in PowerShell, run `./scripts/initialize-workspace.ps1` and `uv sync --locked`. Verify with `uv run --locked pytest -q`. No API key is needed.

The [workspace map](docs/getting_started.md#workspace-map) explains where notebooks, reusable modules, research evidence and evaluation artifacts belong.

## Development workflow

Stable milestones go to `main`. Integrate work on `develop` and branch from it for each `feature/*` change. The first branch is `feature/project-setup`.
