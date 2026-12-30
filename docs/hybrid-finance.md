# 03A.2 · Hybrid financial agent

Open [the notebook](../notebooks/03_MultiAgent_Orchestration/03A_2_Hybrid_Financial_Agent.ipynb) to read the executed examples. To run them, prepare the Phase 2 DEMO snapshot and [both local Ollama models](local-llm.md). The default cutoff is June 1, 2025. All financial values come from the fictional fixtures. There are no live SEC or paid model requests.

## Follow a request

1. [Grounding](../src/nvda_ai/agents/financial_scope.py) reads the original question. It uses the existing alias and financial registries. It checks the action, issuer uniqueness, explicit fiscal year, metric combinations, period and window. A missing issuer or period stops execution before the model is invoked. The user can resubmit a complete question.
2. [LangGraph](../src/nvda_ai/orchestration/hybrid_finance.py) creates one task per issuer and metric in the shared scope. A question can contain up to four tasks. For each task, the local model proposes a tool and copies the authorized issuer, metric and period. The second and subsequent selections see the previous approved AIMessage and ToolMessage. The server controls the cutoff, cadence and window length.
3. The graph rejects any proposal with altered arguments, multiple calls or an unexpected tool. One correction prompt per question explicitly names the expected tool. If the correction budget is exhausted, the deterministic router issues its own validated call. The rejected proposal never executes. Runtime errors and evidence validation exceptions stop the graph.
4. [LangChain tools](../src/nvda_ai/tools/native/finance.py) share the Phase 2 financial pipeline. The first five operations cover an individual amount, quarterly history, percentage growth, ratios and TTM. LangGraph ToolNode injects ToolRuntime. Messages contain a short observation and an artifact with the actual rows. The graph reserves a fifth round for mandatory evidence verification. Verification checks the selected assignment, citations, cutoff, pinned snapshot, replay status and amount against the calculation graph. The model cannot bypass it.
5. The final node renders released figures with their periods, units and limitations. It withholds incomplete comparisons. A partial response can retain an individually supported claim. The template uses no generative summary call. The graph operates on one question at a time, without persistent memory.

## Read the scores

The [30 labeled examples](../evaluation/golden_dataset/financial_03a2.json) are development cases. The [benchmark](../src/nvda_ai/orchestration/financial_benchmark.py) passes only the question to the graph and scores the response afterward. There are 26 actionable questions, including four with two tasks each, and four that stop at grounding. Hence the first-choice denominator is 30 tasks. Mandatory verification is counted separately from model choices.

- **correct_tool** counts first proposals with a parseable tool name matching the expected operation. A malformed structured proposal counts as a miss.
- **correct_call** also requires all arguments to match the task. Corrections and deterministic fallbacks earn no first-attempt credit.
- **passed** checks final action, release status, tool sequence, trace, budgets, values, units, periods and source references. A fully recovered model error can pass.
- **fallback** counts deterministic task substitutions. A retry is distinct from a fallback.

The primary 4B comparison uses schema-constrained JSON mapped to tool calls. The 8B example uses native LangChain tool binding. The examples do not establish comparative model accuracy. The reference labels use fixed fiscal periods and dollar amounts specific to the DEMO snapshot.

## Reproduce

Run `.venv\Scripts\python.exe -m nvda_ai.orchestration.financial_benchmark` from the repository root for fresh 4B calls. Run the notebook to create a CSV and the separate 8B example. Set `REFRESH=True` to force fresh calls inside the notebook. Otherwise it reuses records matching the question, model digest and four implementation files. Force a refresh after changing the data, retrieval code or Ollama runtime. Re-scoring cached records does not repeat model inference or verification.

Inspect `evaluation/results/03a_2/` for per-question JSON files, the 8B example and scores. The JSON contains released data and execution metadata. Hosted LangSmith tracing remains disabled. The local trace root includes financial status, claim count, output tokens, tool rounds, corrections and fallbacks. Individual selector attempts record prompt tokens and latency. The files are excluded from Git.
