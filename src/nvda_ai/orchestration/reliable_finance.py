"""03A.3 route single amounts directly, isolate inference failures and trace quality."""

from datetime import date

from langchain_core.messages import AIMessage

from nvda_ai.agents.financial_scope import LOOKUP
from nvda_ai.agents.reliable_selector import Selector
from nvda_ai.observability.local_trace import LocalTrace

from .hybrid_finance import build, run


class FinancialTrace(LocalTrace):
    """Local LangSmith model spans store counts and decisions, never message bodies."""

    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        self._start("llm", "local_selection", run_id, parent_run_id, metadata)

    on_llm_end = LocalTrace.on_chain_end
    on_llm_error = LocalTrace.on_chain_error

    def on_tool_end(self, output, *, run_id, **kwargs):
        batch = getattr(output, "artifact", None)
        if isinstance(batch, dict):
            with self.lock:
                self.runs[run_id].inputs.update(
                    decision=batch.get("status", "verified"),
                    claims=batch.get("checked", len(batch.get("rows", []))),
                    qualified=sum(x["decision"] == "qualified" for x in batch.get("rows", [])),
                )
        super().on_tool_end(output, run_id=run_id, **kwargs)


def reliable_graph(root, *, fast=True, selector=None, explicit_windows=True):
    selector = selector or Selector(root)

    def select(state):
        scope = state["scope"]
        index = len(state["batches"])
        job = scope.jobs()[index]
        expected = scope.tool(job)
        attempts = state["attempts"]
        if fast and expected == LOOKUP:
            proposal = {
                "index": index,
                "model": None,
                "protocol": "direct",
                "retry": False,
                "repair": "none",
                "expected": expected,
                "proposed": [],
                "valid": True,
                "reason": "DIRECT",
                "tokens": 0,
                "prompt_tokens": 0,
                "seconds": 0,
            }
        else:
            previous = attempts[-1]["reason"] if state["route"] == "retry" else ""
            repair = (
                "transport"
                if previous in {"TIMEOUT", "UNAVAILABLE"}
                else "unassisted"
                if previous
                else ""
            )
            proposal = selector.propose(
                state["question"],
                scope,
                index,
                repair=repair,
                previous=previous,
                prior=state["messages"][-2:] if index else [],
                explicit_window=bool(
                    explicit_windows and (scope.count > 1 or scope.cadence or scope.ttm)
                ),
            )
            if not proposal["valid"] and not state["retries"]:
                return {"attempts": [*attempts, proposal], "route": "retry", "retries": 1}
        # Approved proposals are exact copies of this task. Invalid proposals never execute.
        call = {"name": expected, "args": job.model_dump(), "id": f"task-{index}"}
        return {
            "attempts": [*attempts, proposal],
            "route": "tools",
            "messages": [AIMessage(content="", tool_calls=[call])],
        }

    return build(root, selection_node=select)


def evaluate(graph, question, cutoff=date(2025, 6, 1)):
    result = run(graph, question, cutoff, observer=FinancialTrace())
    attempts = result["attempts"]
    calls = [a for a in attempts if a["protocol"] != "direct"]
    spans = [s for s in result["trace"] if s["type"] == "llm"]
    for span, attempt in zip(spans, calls, strict=False):
        span.update(
            {
                key: attempt[key]
                for key in ["model", "protocol", "reason", "tokens", "prompt_tokens", "repair"]
            }
        )
    quality = {
        "direct": len(attempts) - len(calls),
        "llm_calls": len(calls),
        "rejected": sum(not a["valid"] for a in calls),
        "transport_errors": sum(a["reason"] in {"TIMEOUT", "UNAVAILABLE"} for a in calls),
        "qualified": sum(x["decision"] == "qualified" for x in result["report"]["rows"]),
        "prompt_tokens": sum(a["prompt_tokens"] for a in calls),
    }
    result["trace"][0].update(quality)
    result["outcome"].update(quality)
    return result
