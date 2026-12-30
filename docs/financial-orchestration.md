# Financial analysis with parallel company agents

Open [Notebook 02C.3C](../notebooks/01_Knowledge_Foundation/02C_3C_Commercial_Event_Reconciliation_and_Temporal_Reasoning.ipynb) after preparing the local data and model cache used by 02C.3B. Run the cells in order from the project environment. The financial team uses fictional DEMO data. No SEC contact, model API key or LangSmith account is needed. The retrieval regressions also exercise the existing cached public documents.

## Follow one request

1. The supervisor recognizes supported issuers and distributes a shared financial question using LangGraph Send. Start with one metric and one period. NVIDIA, AMD, Alphabet and Arm use the same specialist implementation with distinct immutable assignments.
2. Each specialist invokes a LangChain tool. It checks issuer scope, invokes the existing financial evidence pipeline and checks the replayed artifact, dates and citations. The graph allows up to four concurrent workers. Within the process the agents serialize optional filing searches to protect the shared Chroma index. Their DuckDB queries can overlap. A tool failure yields a gap for the affected issuer.
3. The reducer rejects duplicate issuers. Collection checks that every assignment returned. The planner requires a compatible unit, period, accounting basis and snapshot for all requested companies before permitting a comparison.
4. The executor subtracts each peer's value from the first issuer in registry order. The validator checks values, units and artifact references against the findings before rendering a report. Enhanced verification blocks a disputed AMD input. The remaining company figures stay visible. The example does not estimate market share.
5. The local callback builds LangSmith RunTrees from LangChain events with hosted tracing disabled. The exported tree records IDs, parents, issuer, timing and execution success. A successful tool call can return insufficient evidence. Inspect the report for release decisions. These deterministic agents use no generative model.

## Reproduce and inspect

Run `.venv\Scripts\python.exe -m pytest -q` on Windows. To execute the full notebook use `.venv\Scripts\python.exe -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=600 notebooks/01_Knowledge_Foundation/02C_3C_Commercial_Event_Reconciliation_and_Temporal_Reasoning.ipynb`.

The notebook writes local files in `evaluation/results/02c_3c/`. Start with `financial_report.json`, `local_trace.json` and `intensity.json`. Inspect `unit_price.json` for source-bound operands and the allocation assumption. The final cell writes `scores.csv`, `gates.json`, `packages.json` and `audit.json`. Replay recomputes a calculation against the current fixture and checks the stored operation, inputs, assumptions and value.

## Interpret the 120 cases

- E01–E90 use the earlier retrieval paths. The previous labels remain intact. This notebook changes the stage in E31, E63, E66, E77 and E80 to buyer receipt. E79 changes from partial to insufficient because a supplier shipment proves neither a buyer order nor receipt.
- E91–E120 add four cases each for entities, lifecycle, transaction identity, measurement and pricing units, three each for certainty and time, and two each for provenance and calculation lineage. E116 uses consecutive 52- and 53-week fixture years. E118 uses the financial graph. The other 28 scan a small synthetic ledger exhaustively. Only the retrieval regressions measure ranking.
- Entity aliases and reviewed ownership groups live in `config/commercial_entities.json` and `config/commercial_origins.json`. The issuer and its mirror count as one family. Strict release requires two reviewed families including an independent one. These reviewed relationships apply only to the synthetic ledger.
- The event parser recognizes a limited English grammar. It keeps order, dispatch, receipt, acceptance, deployment and operation distinct. Contract, parties, stage, product, period, measurement basis, unit and system identify a claim. An incompatible amount blocks that identity. Equal unnumbered transactions in the same period can be indistinguishable.
- Month and quarter labels use calendar boundaries. Incremental amounts may be summed across disjoint windows or distinct documented contracts. Cumulative readings can be differenced on a common basis. Stock snapshots cannot be summed. Duration adjustment compares weekly averages without correcting for seasonality.
- Commercial context remains separate from recognized revenue. The implied component count assumes a uniform rack configuration. The implied price assigns the entire matching payment to the matching received units. No production pricing or sales estimate follows from these fixtures.
