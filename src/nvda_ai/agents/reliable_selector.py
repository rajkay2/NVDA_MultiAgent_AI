"""03A.3 selection experiments. Only validated names and error codes leave the parser."""

import json
from time import perf_counter

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import tracing_context
from ollama import ResponseError

from nvda_ai.agents.financial_scope import GROWTH, HISTORY, LOOKUP, RATIO, TTM, Inputs
from nvda_ai.models.local_finance import chat
from nvda_ai.orchestration.hybrid_finance import PROMPT, Proposal
from nvda_ai.rag.retrieval.intent import ALIASES, REGISTRY
from nvda_ai.tools.native.finance import tools_for

DESCRIPTIONS = {
    LOOKUP: "One amount in USD, including revenue and research_and_development (R&D expense). Excludes percentages and margins.",
    HISTORY: "Multiple quarterly observations ending at the specified period.",
    GROWTH: "YoY or QoQ percentage change across two periods.",
    RATIO: "Single-period percentage: rd_intensity (R&D divided by revenue), gross_margin or operating_margin. Never a dollar amount.",
    TTM: "One trailing twelve-month sum of four quarterly flows.",
}
LIMIT = 96


def diagnose(message, structured, job, expected):
    if structured:
        try:
            candidate = json.loads(message.content)
        except (ValueError, TypeError):
            return None, "INVALID_JSON"
    else:
        if message.invalid_tool_calls:
            return None, "MALFORMED_CALL"
        if not message.tool_calls:
            return None, "NO_CALL"
        if len(message.tool_calls) != 1:
            return None, "MULTIPLE_CALLS"
        candidate = {k: message.tool_calls[0].get(k) for k in ("name", "args")}
    if not isinstance(candidate, dict) or set(candidate) != {"name", "args"}:
        return None, "INVALID_ENVELOPE"
    name = candidate["name"]
    if not isinstance(name, str) or name not in DESCRIPTIONS:
        return None, "UNKNOWN_TOOL"
    args = candidate["args"]
    if not isinstance(args, dict):
        return name, "INVALID_ARGUMENTS"
    if set(Inputs.model_fields) - args.keys():
        return name, "MISSING_ARGUMENT"
    if args.keys() - set(Inputs.model_fields):
        return name, "EXTRA_ARGUMENT"
    if not all(isinstance(v, str) for v in args.values()):
        return name, "INVALID_TYPE"
    if args["metric"] not in REGISTRY:
        return name, "UNKNOWN_METRIC"
    if args["issuer"] not in ALIASES:
        return name, "INVALID_ISSUER"
    for key, value in job.model_dump().items():
        if args[key] != value:
            return name, key.upper() + "_MISMATCH"
    return name, "OK" if name == expected else "WRONG_TOOL"


class Selector:
    def __init__(self, root, name="qwen3:4b", *, native=False, improved=True, focused=True):
        self.structured = not native
        self.focused = focused
        self.name = name
        tools = tools_for(root)[:-1]
        if improved:
            for t in tools:
                t.description = DESCRIPTIONS[t.name]
        self.prompt = PROMPT
        model = chat(name, False).model_copy(update={"num_predict": LIMIT})
        if native:
            self.model = model.bind_tools(tools)
        else:
            self.model = model.model_copy(update={"format": Proposal.model_json_schema()})
            self.prompt += "\nReturn one JSON object with name and args.\n" + "\n".join(
                f"{t.name}: {t.description}" for t in tools
            )

    def propose(
        self, question, scope, index=0, *, repair="", previous="", prior=(), explicit_window=False
    ):
        job = scope.jobs()[index]
        expected = scope.tool(job)
        if self.focused:
            task = f"Current task: {job.model_dump_json()}\nWindow: " + (
                scope.cadence or ("TTM" if scope.ttm else f"{scope.count} period(s)")
            )
        else:
            task = f"Request: {question}\nCurrent task: {job.model_dump_json()}"
        if explicit_window:
            if scope.count > 1:
                window = f"Return a series of {scope.count} individual quarterly observations."
            elif scope.cadence:
                window = f"Compute percentage growth ({scope.cadence}) across two periods."
            elif scope.ttm:
                window = "Sum the trailing twelve months of quarterly flows."
            else:
                raise ValueError("This probe requires a time window")
            task = f"{window}\nCurrent task: {job.model_dump_json()}"
        if repair and repair != "transport":
            task += f"\nRejected: {previous}. Check the units and copy each field exactly."
            if repair == "assisted":
                task += f" Use {expected}."
        start = perf_counter()
        try:
            with tracing_context(enabled=False):
                message = self.model.invoke(
                    [
                        SystemMessage(content=self.prompt),
                        *prior,
                        HumanMessage(content=task + " /no_think"),
                    ]
                )
            name, code = diagnose(message, self.structured, job, expected)
            meta = message.response_metadata
        except (httpx.TimeoutException, TimeoutError):
            name, code, meta = None, "TIMEOUT", {}
        except (httpx.TransportError, ConnectionError):
            name, code, meta = None, "UNAVAILABLE", {}
        except ResponseError as exc:
            if exc.status_code not in {408, 429, 500, 502, 503, 504}:
                raise
            name, code, meta = None, "UNAVAILABLE", {}
        return {
            "index": index,
            "model": self.name,
            "protocol": "structured" if self.structured else "native",
            "retry": bool(repair),
            "repair": repair or "initial",
            "expected": expected,
            "proposed": [name] if name else [],
            "valid": code == "OK",
            "reason": code,
            "tokens": meta.get("eval_count", 0),
            "prompt_tokens": meta.get("prompt_eval_count", 0),
            "stop": meta.get("done_reason", "error"),
            "seconds": round(perf_counter() - start, 3),
        }
