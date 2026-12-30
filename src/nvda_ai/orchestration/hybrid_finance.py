"""03A.2 bounded LangGraph model/tool loop with mandatory verification."""

from datetime import date
from time import perf_counter
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, ValidationError

from nvda_ai.agents.financial_scope import VERIFY, Inputs, Scope, ground
from nvda_ai.models.local_finance import chat
from nvda_ai.observability.local_trace import LocalTrace
from nvda_ai.tools.native.finance import tools_for


class State(TypedDict, total=False):
    question: str
    cutoff: date
    scope: Scope | None
    reason: str
    messages: Annotated[list, add_messages]
    attempts: list
    batches: list
    retries: int
    rounds: int
    route: str
    report: dict


PROMPT = """Select a single financial tool for the current task. Call it exactly once.
Copy issuer, metric and period verbatim from the task. Use history for a series,
growth for percentage changes, ratio for margins or intensity, TTM for trailing
twelve months and metric for one amount. No values, SQL, commentary or examples."""


def prepare(state):
    scope, reason = ground(state["question"], state["cutoff"])
    return {
        "scope": scope,
        "reason": reason,
        "batches": [],
        "messages": [],
        "attempts": [],
        "retries": 0,
        "rounds": 0,
        "route": "select" if scope else "finish",
    }


def matches(call, scope, job):
    try:
        return call["name"] == scope.tool(job) and Inputs.model_validate(call["args"]) == job
    except (KeyError, ValueError, TypeError):
        return False


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Literal[
        "get_financial_metric",
        "get_financial_history",
        "calculate_growth",
        "calculate_financial_ratio",
        "calculate_ttm",
    ]
    args: Inputs


def build(root, name="qwen3:4b", model=None, *, native=False, selection_node=None):
    tools = tools_for(root, compact=selection_node is not None)
    constrained = model is None and not native
    prompt = PROMPT
    if model is None and selection_node is None:
        model = chat(name, False).model_copy(update={"num_predict": 256})
        if native:
            model = model.bind_tools(tools[:-1])
        else:
            model = model.model_copy(update={"format": Proposal.model_json_schema()})
            prompt += "\nReturn one JSON object with name and args.\n" + "\n".join(
                f"{t.name}: {t.description}" for t in tools[:-1]
            )

    def select(state):
        i = len(state["batches"])
        scope = state["scope"]
        job = scope.jobs()[i]
        prior = state["messages"][-2:] if i else []
        repair = state["route"] == "retry"
        task = f"Request: {state['question']}\nCurrent task: {job.model_dump_json()}"
        if repair:
            task += f"\nInvalid proposal. Use {scope.tool(job)} and copy these fields exactly."
        start = perf_counter()
        response = model.invoke(
            [SystemMessage(content=prompt), *prior, HumanMessage(content=task + " /no_think")]
        )
        calls = response.tool_calls
        if constrained:
            try:
                calls = [Proposal.model_validate_json(response.content).model_dump()]
            except ValidationError:
                calls = []
        single = len(calls) == 1 and not response.invalid_tool_calls
        valid = bool(single and matches(calls[0], scope, job))
        meta = response.response_metadata
        attempt = {
            "index": i,
            "retry": repair,
            "expected": scope.tool(job),
            "proposed": [x["name"] for x in calls],
            "valid": valid,
            "tokens": meta.get("eval_count", 0),
            "prompt_tokens": meta.get("prompt_eval_count", 0),
            "seconds": round(perf_counter() - start, 3),
        }
        changes = {"attempts": state["attempts"] + [attempt]}
        if not valid and state["retries"] < 1:
            return {**changes, "route": "retry", "retries": state["retries"] + 1}
        # Never pass an invalid call through. Only use the independently grounded task.
        call = {"name": scope.tool(job), "args": job.model_dump(), "id": f"task-{i}"}
        if valid:
            call.update(name=calls[0]["name"], args=calls[0]["args"])
        return {
            **changes,
            "route": "tools",
            "messages": state["messages"] + [AIMessage(content="", tool_calls=[call])],
        }

    def observe(state):
        result = state["messages"][-1]
        rounds = state["rounds"] + 1
        if (
            not isinstance(result, ToolMessage)
            or result.status != "success"
            or not result.artifact
            or rounds > 5
        ):
            raise ValueError("Missing or invalid tool evidence")
        if result.name == VERIFY:
            return {"route": "finish", "rounds": rounds}
        batches = state["batches"] + [result.artifact]
        if len(batches) < len(state["scope"].jobs()):
            return {"batches": batches, "rounds": rounds, "route": "select"}
        check = AIMessage(content="", tool_calls=[{"name": VERIFY, "args": {}, "id": "check"}])
        return {
            "batches": batches,
            "rounds": rounds,
            "route": "tools",
            "messages": state["messages"] + [check],
        }

    graph = StateGraph(State)
    graph.add_node("ground", prepare)
    graph.add_node("select", selection_node or select)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=False))
    graph.add_node("observe", observe)
    graph.add_node("finish", finish)
    graph.add_edge(START, "ground")
    for node, options in [
        ("ground", ["select", "finish"]),
        ("select", ["retry", "tools"]),
        ("observe", ["select", "tools", "finish"]),
    ]:
        graph.add_conditional_edges(
            node, lambda s: s["route"], {k: "select" if k == "retry" else k for k in options}
        )
    graph.add_edge("tools", "observe")
    graph.add_edge("finish", END)
    return graph.compile()


def finish(state):
    scope = state["scope"]
    batches = state["batches"]
    rows = [row for batch in batches for row in batch["rows"]]
    if not scope:
        return {
            "report": {
                "status": "clarify",
                "summary": state["reason"],
                "rows": [],
                "action": "clarify",
            }
        }
    last = state["messages"][-1]
    if last.name != VERIFY or last.artifact["checked"] != len(rows):
        raise ValueError("Unverified report")
    status = "supported"
    if any(b["status"] != "supported" for b in batches):
        status = (
            "partial"
            if rows
            else "conflict"
            if any(b["status"] == "conflict" for b in batches)
            else "insufficient"
        )
    if scope.action == "compare":
        for metric in scope.metrics:
            group = [r for b in batches if b["job"]["metric"] == metric for r in b["rows"]]
            keys = {
                (
                    r["period"],
                    r["unit"],
                    r["snapshot"],
                    tuple(
                        sorted(
                            {s["accounting_basis"] for s in r["citations"] if s["role"] == "input"}
                        )
                    ),
                )
                for r in group
            }
            if rows and (
                len(keys) != scope.count or len(group) != scope.count * len(scope.issuers)
            ):
                status = "partial"
    lines = ["Fictional DEMO figures. " + status]
    for row in rows:
        lines.append(
            f"{row['issuer']} {row['metric']} {row['period']} = {row['value']:.4f} {row['unit']} ({row['decision']})"
        )
    for b in batches:
        for gap in b["gaps"] + b["limitations"]:
            lines.append(b["job"]["issuer"] + " · " + gap)
    if scope.action == "compare" and status != "supported":
        lines.append("Comparison withheld. Individual available claims only.")
    return {
        "report": {
            "status": status,
            "action": scope.action,
            "summary": "\n".join(lines),
            "rows": rows,
        }
    }


def run(graph, question, cutoff=date(2025, 6, 1), *, observer=None):
    observer = observer or LocalTrace()
    with tracing_context(enabled=False):
        state = graph.invoke(
            {"question": question, "cutoff": cutoff},
            config={"callbacks": [observer], "run_name": "hybrid_finance", "recursion_limit": 24},
        )
    report = state["report"]
    trace = observer.export()
    attempts = state["attempts"]
    outcome = {
        "status": report["status"],
        "rounds": state["rounds"],
        "retries": state["retries"],
        "fallback": sum(
            not a["valid"] and (i + 1 == len(attempts) or attempts[i + 1]["index"] != a["index"])
            for i, a in enumerate(attempts)
        ),
        "output_tokens": sum(a["tokens"] for a in attempts),
        "claims": len(report["rows"]),
        "paid_api_usd": 0,
    }
    trace[0].update(outcome)
    return {
        "report": report,
        "trace": trace,
        "attempts": attempts,
        "outcome": outcome,
        "calls": [m.name for m in state["messages"] if isinstance(m, ToolMessage)],
    }
