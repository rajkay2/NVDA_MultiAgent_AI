# 03A.3 · Financial agent reliability and tool selection

Use the [executed notebook](../notebooks/03_MultiAgent_Orchestration/03A_3_Financial_Agent_Reliability_and_Tool_Selection.ipynb) to inspect results without running Ollama. For local execution, prepare the Phase 2 synthetic financial snapshot and [both Qwen3 models](local-llm.md). Use the locked Python environment. Keep the server on loopback. The notebook uses no external financial downloads, hosted tracing or paid inference.

## Reproduce the experiment

Run the notebook from top to bottom. Set `REFRESH=True` to replace all saved measurements. When false, the notebook reads local records and re-scores them. Missing record sets run locally. Force a refresh after a model, dataset, retrieval or prompt change. Allow several minutes on a laptop CPU. The paired trials switch between two local model tags and unload each tested tag at the end.

From the project root, these commands run the controlled trials and the benchmark separately. The notebook runs the independent development window probe and writes CSV reports.

```powershell
.\.venv\Scripts\python.exe -m nvda_ai.orchestration.selection_trials
.\.venv\Scripts\python.exe -m nvda_ai.orchestration.reliability_trials
.\.venv\Scripts\python.exe -m pytest -q
```

## Design

- The [selector](../src/nvda_ai/agents/reliable_selector.py) distinguishes USD amounts from percentage ratios and supplies the grounded task separately from the full question. It checks raw JSON shape, field names, duplicates in the request scope, types, issuer, metric and period. Rejections store a category and known tool name. Unknown values and raw invalid model output stay out of logs.
- [Selection trials](../src/nvda_ai/orchestration/selection_trials.py) reproduce the five earlier misses with a shared 96-token output limit. The first comparison changes only descriptions. The next removes the original question and adds a compact window field. The retry pair starts from the same original rejection. Both receive the error code, but only assisted retries receive the expected tool. A04 and A16 are the paired native and structured tasks for each model. Time measurements include any startup and prompt formatting overhead. Qwen3 4B and 8B use the same task, context, seed, temperature and budget. This small sample tests interoperability.
- [Reliable routing](../src/nvda_ai/orchestration/reliable_finance.py) bypasses model selection only for single-period amount tasks. It still validates scope, executes the real tool and verifies evidence. The graph can handle mixed model and direct routes. The model receives a compact previous observation with up to two released figures, units, periods and decisions. Full artifacts stay in graph state. Verification is mandatory before final release. The report renderer is deterministic.
- A question permits one retry in total. A timeout, lost connection or transient server error triggers a repeat without a tool hint when budget remains. A bad financial proposal receives an error code and no tool hint. On exhaustion, the validated deterministic router constructs the call. Unexpected exceptions, snapshot corruption and failed evidence checks stop execution. Offline tests inject transport failures. No production outages are induced.
- The local LangSmith callback records model spans and tool quality without prompt or answer bodies. The trace root reports calls, direct routes, retries, fallback tasks, rejected proposals, infrastructure errors, token counts, qualified claims and final status. A tool marked successful can still return no usable data.

## Interpret the 50 questions

The [scorer](../src/nvda_ai/orchestration/reliability_trials.py) keeps the [30 earlier cases](../evaluation/golden_dataset/financial_03a2.json) and [20 extra cases](../evaluation/golden_dataset/financial_03a3_holdout.json) distinct. Only the question is submitted. The extra phrasing and scope combinations reuse the same DEMO figures and fiscal cutoff of June 1, 2025. They were excluded from prompt design trials. They test generalization within that vocabulary, not performance on new filings or new issuers.

Report model first attempts only over tasks actually sent to the model. Each direct operation counts separately. The five financial operations share a mandatory verification round per actionable question. Report-level matches check action, status, exact tool sequence and trace, financial rows, units, periods, artifact and citation presence. A matched abstention counts as a correct response. A recovered answer can pass even when its model proposal failed.

See `evaluation/results/03a_3/` for model digests, trial records, question-level JSON, paired routes and CSV summaries. The individual records are local and excluded from Git. The direct routing experiment compares three development questions using the full verified report and tool sequence on both paths.

## Time-window revision

The original short prompt records stay in the top-level results directory. Six post-hoc probes on development questions use explicit instructions for a quarterly series, a growth comparison or a trailing sum. The revised agent uses this wording by default. Pass `explicit_windows=False` to `reliable_graph` for the original behavior.

The benchmark stores a separate second run in `explicit/`. This uses the same 50 questions after inspecting first-run errors, so treat the comparison as exploratory. The original 20 held-out predictions stay unchanged. New questions are needed for an independent assessment of the revised prompt.
