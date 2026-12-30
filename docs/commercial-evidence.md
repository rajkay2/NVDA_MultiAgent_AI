# 02C.3B · Commercial evidence modeling and validation

Run [the notebook](../notebooks/01_Knowledge_Foundation/02C_3B_Commercial_Evidence_Modeling_and_Validation.ipynb) with the project kernel after [02C.3A](evidence-reliability.md). Keep the original demo archive, five cached public articles and the two local CPU models. All evaluation runs locally without live SEC access, hosted inference or a paid fallback.

## Using a package

[research](../src/nvda_ai/rag/retrieval/commercial_validation.py) takes a root directory, question, knowledge cutoff, mode, optional search library and verification policy. Pass only the first returned object to a specialist. The second contains the private audit. Financial replay continues to use 02C.3A’s pinned archive and private graph directory.

Read the support decision, individual decisions and limitations before using any numbers. In a partial response only supported facets have evidence. Conflicts and missing strict verification block release. An empty result does not establish zero orders, shipments or payments. A financial VERIFIED label reflects the existing financial eligibility checks. Source independence has a separate decision.

| Policy | Behavior |
|---|---|
| standard | Keep 02C.3A behavior, including an explicit request for independent evidence. Used for the original 60 regression cases. |
| enhanced | Default for new requests. Check available supplemental financial sources even when the question omits corroboration. Block comparable conflicts and disclose unavailable support. |
| strict | Require independent coverage of every financial input before releasing financial observations. |
| diagnostic | Keep diagnostics private and withhold the specialist payload. |

The current supplemental registry is restricted to fictional financial sources in DEMO. Strict verification does not create independent public sources. Public commercial statements remain qualified. The independent-source policy covers financial inputs only.

## Interpreting events

The [commercial parser](../src/nvda_ai/rag/retrieval/commercial_events.py) binds a verb, actor, product, amount and unit within a supported clause. The event includes source ID, publisher, URL, edition, content hash and offsets into the normalized passage. An explicit system antecedent can supply context for a configuration. An unknown party remains null. The parser preserves a period when stated and distinguishes dollar amounts, dollars per unit, hourly rental prices and percentage discounts.

- E24 and E67 separate a system specification from shipped GPUs. A shipment of racks does not establish a disclosed shipment quantity in accelerators.
- E26 and E61 distinguish an announced deployment from completed delivery.
- E71 checks a sentence with two buyers and two products. E81 distinguishes the month May from uncertain future language.
- E77 to E80 request multiple stages. Separate observations can describe the same units. Never add an order, a shipment and a deployment together to estimate total demand.
- E85 to E87 check conflict discovery and strict verification. E88 to E90 use eligible observations from the synthetic financial archive.
- Separate [calendar probes](../src/nvda_ai/rag/retrieval/calendar_probes.py) exercise the actual graph replay and interval checks in temporary in-memory DuckDB tables. These include off-calendar fiscal years, a 53rd week and one-day gaps and overlaps. They do not count as additional benchmark questions.

The parser supports a bounded English vocabulary and a finite actor list. It groups reported deliveries and shipments in the shipped stage. Preserve the original quotation if direction matters. Complex contracts, multiple transactions in one clause, currencies other than USD and general entity resolution need separate review. In a mixed filing request the existing filing search remains isolated from the commercial fixture collection. Missing commercial details cannot be filled with synthetic data from another collection.

## Evaluation and scope

The [benchmark](../src/nvda_ai/rag/retrieval/commercial_benchmark.py) combines the prior 60 questions with [30 new cases](../evaluation/golden_dataset/integrated_02c_3b.json). The first 24 additions use the existing archive, cached public documents or [development bulletins](../data/samples/commercial/development.json). Six reserved cases use a [disjoint document collection](../data/samples/commercial/holdout.json) loaded last. Both bulletin collections are authored fictional exercises. Their prices, dates, quantities and relationships are invented. None should inform commercial conclusions. The held-out documents were omitted from the development run and become regression material after evaluation. This is not independent validation on unfamiliar public companies.

The [retriever](../src/nvda_ai/rag/retrieval/commercial_search.py) extends AMD-focused retrieval with lexical searches for memory, bandwidth, system sizes, efficiency, GPU and CPU counts, timing, volume and pricing. It prioritizes candidates supporting additional requested stages. The small fixture collections use BM25 and structured matching across all eligible texts before returning five. Their ranking metrics are reported separately from the graded public articles.

The scorer checks the exact expected event set for new cases, comparing parties, product, value, unit, stage and source. Citation checks locate the original text. Publication dates and corpus boundaries are checked separately. Period filtering and price basis are also exercised by focused tests. The graded public search targets remain 0.90 mean direct MRR@5 and 0.90 mean nDCG@5. All expected decisions must pass, including withheld cases.

Filing reconciliation uses unique source identities per request. Required inputs include unmatched requests. Retrieved inputs have a relevant candidate. Matched inputs passed reconciliation before release. Released input counts exclude withheld evidence, and raw link counts may include several passages per input. Conflict-withheld inputs are a subset of all withheld inputs. For E54 the original matching filing is correctly counted even though the contradiction blocks the result.

## Reproduce and inspect

Run `uv run --locked pytest -q` for the repository suite. Run all notebook cells to generate the following ignored local artifacts under `evaluation/results/02c_3b/`.

| File | Contents |
|---|---|
| `scores.csv` | Case, policy, expected-event agreement, filing counts, ranking metrics, latency and cost |
| `packages.json` | Released packages, including synthetic flags, event evidence and limitations |
| `diagnostics.json` | Before and after candidate order, private graph references and reconciliation counts |

Keep the diagnostics and private graphs local. The reported cost covers paid APIs only. Local compute and storage are excluded.
