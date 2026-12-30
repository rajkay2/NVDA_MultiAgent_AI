# 02C.3A · Evidence reliability and retrieval hardening

Open [the executed notebook](../notebooks/01_Knowledge_Foundation/02C_3A_Evidence_Reliability_and_Retrieval_Hardening.ipynb) after [02C.3](evidence-validation.md). Run all cells with the project kernel. Use the June 1, 2025 01B demo DuckDB snapshot, cached company articles, local MiniLM encoder and CPU reranker from 02A and 02B. The local Chroma cache can build a new cutoff-specific index from existing files. The run never requests SEC data, downloaded model files, paid inference or API keys.

## Read a package

[assess](../src/nvda_ai/rag/retrieval/reliability.py) returns a specialist package and a private trace. Only send the first to a specialist. Use the individual decisions and limitations together with the quality field.

| Support | Quality | Downstream use |
|---|---|---|
| supported | VERIFIED | All requested facets were covered and financial rows are eligible under the financial policy. This label alone makes no claim about source independence. |
| supported | QUALIFIED | Keep the recorded limitations with the financial value or company statement. |
| partial | PARTIAL | Use only the rows or excerpts released for supported facets. Identify the unresolved requests explicitly. |
| insufficient, conflict or clarify | BLOCKED | Withhold claims and citations. Use the gaps to explain the decision. |

The partial policy handles supplemental commercial and independence questions. Existing financial comparison, filing and reconciliation checks remain conservative. A failed financial comparison may suppress both issuers. The benchmark contains qualified financial observations and company statements. It does not establish how often VERIFIED would occur in practice.

## Follow the checks

1. [Claim support](../src/nvda_ai/rag/retrieval/claim_support.py) separates announced, planned, ordered, shipped, deployed and operational quantities. Actuals require an affirmative stage-specific quantity. Transaction prices and discounts require transaction evidence. The system preserves source offsets, checks requested product identifiers in the released text and can include an adjacent antecedent. A software version can use a second excerpt from the same article. These are bounded English patterns. Unrecognized phrasing, multi-party relationships and ambiguous dates still require review.
2. The release decision tracks financial, filing, commercial and independence requirements separately. In E31 the Oracle announcement cannot establish actual shipments. In E40 the qualifying revenue remains available and the discount is unresolved. E24 includes the product identifier with the GPU and CPU counts.
3. [Snapshot replay](../src/nvda_ai/rag/retrieval/snapshot_replay.py) writes a versioned JSON artifact for each financial branch, named by its content digest. Reloading verifies the digest, pins the requested DuckDB version and checks the original source fields, amounts, fiscal periods, operation types and operand order. Reconstructing the graph from the database provides an additional check. Four consecutive quarters are required for TTM. A residual Q4 requires a matching year and Q1 through Q3. Only successful graph roots count toward reproduction. Partial and empty graphs have separate counts.
4. To replay E06 later, open its artifact filename from the diagnostics file and pass its path under the private directory to `restore(root, path)`. The corresponding read-only snapshot must still be present. A digest detects file changes relative to its name. It does not authenticate the archive owner.
5. [Provenance](../src/nvda_ai/rag/retrieval/provenance.py) checks explicitly requested independent corroboration against the [source registry](../config/evidence_origins.json). The [supplemental records](../data/samples/engineering/corroboration.json) are fictional and isolated to DEMO. E52 simulates an independent agreement, E53 a mirror and E54 a contradiction. An independent match requires every distinct input to be covered. No real third-party financial source has been certified. The contradictory fixture is consulted only for explicit corroboration searches.
6. [Facet ranking](../src/nvda_ai/rag/retrieval/facet_ranking.py) preserves the original candidates, adds focused lexical searches for product enumeration, software stack and version, then prioritizes additional evidence coverage and publisher relevance. The notebook compares six configurations on E23. The production of benchmark scores uses each question's initial retrieval strategy plus the targeted second stage. The two stages share the same source cutoff.

## Evaluate the result

The [scorer](../src/nvda_ai/rag/retrieval/reliability_benchmark.py) combines the [30 original cases](../evaluation/golden_dataset/integrated_02c_3.json) and [30 additions](../evaluation/golden_dataset/integrated_02c_3a.json) by ID. The additional groups cover 5 adoption, 4 pricing, 5 multiple-requirement, 3 identity, 4 fiscal, 3 provenance, 4 AMD and 2 cutoff cases. The nine reserved cases were specified before development and omitted from the development run. All 60 are now regression examples. The same underlying articles and similar question wording occur across splits. For a future generalization test, obtain fresh sources and independently judged questions.

The notebook checks per-case status, expected missing facets on partial releases, financial quality, exact values and periods, graph results, citations, temporal and corpus isolation. The 17 graded questions use direct MRR@5 and exponential-gain nDCG@5. The six-strategy experiment is a single case study. Before and after averages use the same 17 questions. Reference labels never enter the search or validation calls.

The gates require at least 0.90 for each mean ranking score, 95% evidence retention, complete numerical, replay and citation checks, no false acceptance or rejection, no temporal leakage or corpus mixing and zero paid API fees. Individual reference cases also require all expected markers. The dollar measure excludes local compute and storage.

Generated files stay under the Git-ignored `evaluation/results/02c_3a/` directory.

| File | Contents |
|---|---|
| `scores.csv` | One line per question, including the split, initial and final ranking metrics, graph counts, cost and latency |
| `packages.json` | Specialist projections with decisions and limitations |
| `diagnostics.json` | Initial and final passage rankings and graph references |
| `private/*.json` | Financial audit objects, including blocked or incomplete source records. Keep these local. |

Run `uv run --locked pytest -q` for the full suite. The [reliability tests](../tests/integration/test_reliability.py) exercise graph mutations, cutoff and origin checks, product and buyer mismatches, unsupported forecasts and ranking thresholds.
