# MAMR | NVIDIA’s position in the AI economy

How competitive would Google, AMD and Arm-based systems need to be on product capability, price and available volume to shift AI workloads away from NVIDIA?

MAMR (Multi Agent Market Researcher) will compare single-agent research with parallel company specialists and a full competitive simulation. An OCI procurement example illustrates how migration costs, supply limits and an NVIDIA counteroffer can change the buyer’s decision.

**Status** — Phase 1. [Notebook 01 · Data ingestion](notebooks/01_Knowledge_Foundation/01_Data_Ingestion.ipynb) runs offline with synthetic fixtures. See the [ingestion guide](docs/ingestion.md), [environment setup](docs/getting_started.md) and [project design](docs/Project3-Design.md). No investment conclusions can be drawn from the example data.

## Start here

1. Run [01 · Data ingestion](notebooks/01_Knowledge_Foundation/01_Data_Ingestion.ipynb) to create the offline snapshot.
2. Run [01B · Financial and competitive data engineering](notebooks/01_Knowledge_Foundation/01B_Financial_and_Competitive_Data_Engineering.ipynb) to inspect metric coverage, verify fourth-quarter figures and compare procurement evidence. See the [01B guide](docs/engineering.md).
3. Follow [index preparation](docs/indexing.md) and run [02A · Document processing and vector indexing](notebooks/01_Knowledge_Foundation/02A_Document_Processing_and_Vector_Indexing.ipynb) to build separate local Chroma indexes for fictional examples and public company documents.
4. Follow the [retrieval guide](docs/retrieval.md) and run [02B · Advanced hybrid retrieval](notebooks/01_Knowledge_Foundation/02B_Advanced_Hybrid_Retrieval.ipynb) to compare seven local retrieval strategies on 20 graded questions.
5. Run [02B.1 · Retrieval diagnostics](notebooks/01_Knowledge_Foundation/02B_1_Retrieval_Diagnostics.ipynb) with the same caches to compare revised judgments, lexical retrieval, evidence coverage and abstention.
6. Run [02C.1 · Structured financial retrieval](notebooks/01_Knowledge_Foundation/02C_1_Structured_Financial_Retrieval.ipynb) against the read-only 01B demo archive. The [financial retrieval guide](docs/financial-retrieval.md) covers request routing, comparison modes and withheld results.
7. Run [02C.1A · Financial retrieval validation](notebooks/01_Knowledge_Foundation/02C_1A_Financial_Retrieval_Validation.ipynb) to check scope, source records, reporting periods and release decisions across [25 synthetic cases](evaluation/golden_dataset/financial_02c_1a.json).
8. Run [02C.2 · Integrated hybrid retrieval](notebooks/01_Knowledge_Foundation/02C_2_Integrated_Hybrid_Retrieval.ipynb) to link financial claims with retrieved filing passages. The [integration guide](docs/integrated-retrieval.md) covers parallel retrieval, calculation dependencies and separate public examples.
9. Run [02C.3 · Integrated evidence validation and evaluation](notebooks/01_Knowledge_Foundation/02C_3_Integrated_Evidence_Validation_and_Evaluation.ipynb) to replay calculations, check filing inputs and score what specialists receive across 30 offline cases. See the [validation guide](docs/evidence-validation.md).
10. Run [02C.3A · Evidence reliability and retrieval hardening](notebooks/01_Knowledge_Foundation/02C_3A_Evidence_Reliability_and_Retrieval_Hardening.ipynb) to distinguish plans from actuals, review partial releases, restore pinned calculation graphs and evaluate 60 questions. See the [reliability guide](docs/evidence-reliability.md).
11. Run [02C.3B · Commercial evidence modeling and validation](notebooks/01_Knowledge_Foundation/02C_3B_Commercial_Evidence_Modeling_and_Validation.ipynb) to check buyer and seller relationships, shipment stages, pricing units and verification policies across 90 cases. See the [commercial evidence guide](docs/commercial-evidence.md).
12. Run [02C.3C · Financial analysis with parallel company agents](notebooks/01_Knowledge_Foundation/02C_3C_Commercial_Event_Reconciliation_and_Temporal_Reasoning.ipynb) to follow LangChain tool calls through a LangGraph supervisor, planner and executor, inspect local LangSmith traces and run 120 checks. See the [financial orchestration guide](docs/financial-orchestration.md).
13. Follow the [Ollama setup guide](docs/local-llm.md), then run [03A.1 · Local LLM and LangChain](notebooks/03_MultiAgent_Orchestration/03A_1_Local_LLM_and_LangChain.ipynb) to compare Qwen3 4B and 8B on eight structured financial requests using CPU inference.
14. Run [03A.2 · Hybrid financial agent](notebooks/03_MultiAgent_Orchestration/03A_2_Hybrid_Financial_Agent.ipynb) to follow six LangChain tools through LangGraph, inspect local LangSmith traces and distinguish initial model choices from verified results. See the [agent guide](docs/hybrid-finance.md).
15. Review [03A.3 · Financial agent reliability and tool selection](notebooks/03_MultiAgent_Orchestration/03A_3_Financial_Agent_Reliability_and_Tool_Selection.ipynb) for seven controlled experiments, a 50-question benchmark, local model traces and separate scoring of direct routes and fallback decisions. See the [reproduction guide](docs/financial-reliability.md).

From the repository root in PowerShell, run `./scripts/initialize-workspace.ps1` and `uv sync --locked`. Verify with `uv run --locked pytest -q`. No API key is needed.

The [workspace map](docs/getting_started.md#workspace-map) explains where notebooks, reusable modules, research evidence and evaluation artifacts belong.

## Development workflow

Stable milestones go to `main`. Integrate work on `develop` and branch from it for each `feature/*` change. The first branch is `feature/project-setup`.
