# 03A.1 · Local financial request extraction

Use [the executed notebook](../notebooks/03_MultiAgent_Orchestration/03A_1_Local_LLM_and_LangChain.ipynb) to inspect the comparison without running any inference. For a new run use the project's Python 3.12 environment and the Ollama Windows application.

## Setup on Windows

From the project root, run these commands once if the dependencies and models are missing.

```powershell
winget install --id Ollama.Ollama --exact --source winget
uv sync --locked
```

Open Ollama, then open a new terminal so it picks up the updated PATH. Use the default loopback endpoint. The two downloads total approximately 7.7 GB. Neither needs a paid model API key.

```powershell
ollama pull qwen3:4b
ollama pull qwen3:8b
ollama list
uv run --locked jupyter lab
```

Choose the project kernel and run the notebook from top to bottom. If Ollama is installed but unreachable, launch the app or run `ollama serve` in another terminal. Avoid running two servers on port 11434. Do not run competing inference workloads while measuring. The notebook unloads each tested tag when finished.

## Inspect the experiment

- [Local model adapter](../src/nvda_ai/models/local_finance.py) runs ChatOllama against 127.0.0.1, bypasses environment proxies, disables redirects and turns off hosted LangSmith tracing for invocations. It permits two model names and checks local installation before inference. No automatic model downloads or cloud fallback are used.
- [Eight labeled requests](../evaluation/golden_dataset/financial_03a1.json) cover one and multiple issuers, aliases, multiple metrics and missing information. Only the question and shared instructions enter each invocation. Expected answers stay in the evaluator. These development cases include the initial smoke-test question. They are not held-out accuracy estimates.
- A fixed seed, zero temperature and the same prompt reduce variation. The first plain-text call includes model loading. The eight structured requests use a JSON schema. Record missing or wrong fields as misses even when JSON parses. Output tokens per second excludes prompt processing. Model versions, OS cache, CPU power settings and other applications can change timings.
- Inspect `evaluation/results/03a_1/` for per-model JSON, runtime settings, model digests, scores and a summary. The notebook overwrites those local artifacts on subsequent runs. Only the notebook outputs are committed.
- The model extracts research scope. There is no financial retrieval or calculation in this experiment. A supported schema does not establish accurate tool selection. Test tool invocation separately in 03A.2.
