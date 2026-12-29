# 02C.2 · Integrated hybrid retrieval

[Open the notebook](../notebooks/01_Knowledge_Foundation/02C_2_Integrated_Hybrid_Retrieval.ipynb) after running [01 and 01B](engineering.md) in demo mode and completing the [02B preparation](retrieval.md). The first preparation downloads the free model files and public pages. The notebook uses cached inputs only. Start Jupyter with `uv run --locked jupyter lab` and run all cells. A fresh demo requires its June 1, 2025 archive and document manifest. Section 8 requires the five cached articles through December 31, 2025.

## Request and execution

[make_plan](../src/nvda_ai/rag/retrieval/research_plan.py) parses a bounded financial vocabulary. Pass the document question explicitly with `documents=` for complex requests. A dated roadmap or filing clause can also be split automatically. The financial year selects financial reporting slots. A year in a dated roadmap or announcement clause selects a calendar publication year by default. Override this with `publication_year=`. The common cutoff limits both publication and edition dates and requires a matching financial snapshot. A document's publication date does not establish when a forecast event occurred.

[run](../src/nvda_ai/rag/retrieval/integrated.py) returns a typed package plus an internal audit. A mixed request submits two jobs to a local thread pool. The financial job reads DuckDB. The document job ranks the requested publishers and eligible shared announcements using the cached Chroma indexes. Chunks use stable identifiers across multiple filings per issuer. Configuration F is the single-question default. A conjunction selects Protected BM25. Explicit strategies also include BM25-clean and MMR. Ranking is a candidate search. Category labels are keyword hints. The support screen is advisory.

| Mode | Financial archive | Document collection |
|---|---|---|
| DEMO | Synthetic 01B | Synthetic 01 manifest |
| PUBLIC_DOCUMENTS | Unavailable by design | Cached public announcements |
| LOCAL_RESEARCH | Non-synthetic 01B | Local non-synthetic 01 manifest |
| DIAGNOSTIC | Explicit version, inspection only | Matching corpus with suppressed excerpts |

Use a fresh LocalDocuments instance after changing cached source files. Financial reads are read-only. Building missing document indexes and saving local results writes to ignored workspace folders. No model keys or paid inference are required.

## Reading results

- A question about a six-month window or an ambiguous change stops before SQL. A prior-quarter comparison returns two rows. Specify absolute or percentage change and QoQ or YoY for a calculated change. Plain revenue growth retains the 02C.1 YoY convention.
- [Financial evidence](../src/nvda_ai/rag/retrieval/financial_evidence.py) retains per-row qualifications. COMPARABLE requires verified compatible inputs. QUALIFIED_COMPARISON retains the input caveats. NOT_COMPARABLE blocks joint interpretation. REVIEW_REQUIRED flags a discrepancy, including unusual adjacent-quarter durations. NOT_REQUESTED covers standalone lookups.
- Calculation nodes reference filing leaves and intermediate nodes by ID. The graph reproduces the Q4 residual before summing TTM quarters. A discrepancy blocks the affected release. Incomplete TTM windows retain available source references without publishing a total. Future slots are listed separately where the fiscal schedule supplies dates.
- Filing links require an exact issuer, accession, period end, tag, USD table header and amount in the supported two-column layout. The four demo matches are intra-filing checks. They are not independent corroboration. Different layouts may need a dedicated parser. A conflicting linked amount suppresses financial rows and requires review.
- A complete retrieval means no detected gap. Preserve the distinction between company announcements and confirmed shipments. A missing price is unknown. No language model generates conclusions here.

## Outputs and checks

Under `evaluation/results/02c_2/`, inspect `demo_released.json` and `public_released.json` separately. The corresponding audit files contain full candidate text, calculation dependencies and inspection records. Keep these out of downstream answers. Timings are individual local observations and include cache effects.

Run `uv run --locked pytest -q tests/integration/test_integrated.py` for isolated tests. A barrier verifies worker overlap. Other cases cover financial safeguards, missing documents, temporal filtering, conflict handling and corpus isolation. The 30-question integrated evaluation is reserved for 02C.3.
