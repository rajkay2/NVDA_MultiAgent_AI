"""03D. Local Qwen planning and constrained writing over verified financial claims."""

import json
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from ollama import ResponseError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nvda_ai.models.local_finance import chat

from .financial_report import State, execute, render, steps, validate
from .financial_supervisor import authorized, build_team
from .reliable_finance import FinancialTrace


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    clause: int
    metric: str
    issuers: list[str]
    operation: Literal["lookup", "difference"]


class Analysis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tasks: list[Request] = Field(min_length=1, max_length=16)


class Outline(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sentences: list[str] = Field(min_length=1, max_length=256)


class SystemState(State, total=False):
    findings: dict
    planning: str
    planner_diagnostic: dict
    relative: list[dict]
    proposal: list[str]
    attempts: int
    feedback: str
    verdict: str


def local(name, schema):
    return chat(name, False).model_copy(
        update={"format": schema.model_json_schema(), "num_predict": 768}
    )


def ask(model, schema, instruction, data):
    response = model.invoke(
        [
            SystemMessage(content=instruction),
            HumanMessage(content=json.dumps(data, default=str) + " /no_think"),
        ]
    )
    return schema.model_validate_json(response.content)


MODEL_ERRORS = (ValueError, ConnectionError, TimeoutError, httpx.HTTPError, ResponseError)


def plan_with_diagnostics(model, schema, instruction, payload, expected, check):
    """Keep structured failure reasons and a bounded local model response for review."""
    diagnostic = {"model": "qwen3:4b", "expected": expected, "attempted": True}
    try:
        response = model.invoke(
            [
                SystemMessage(content=instruction),
                HumanMessage(content=json.dumps(payload, default=str) + " /no_think"),
            ]
        )
        raw = response.content
        diagnostic.update(
            output=str(raw)[:4096],
            tokens=response.response_metadata.get("eval_count"),
            stop=response.response_metadata.get("done_reason"),
        )
        proposed = schema.model_validate_json(raw).model_dump()
        diagnostic["proposed"] = proposed
        reason = check(proposed)
        if reason:
            diagnostic["reason"] = reason
            return None, diagnostic
        diagnostic["reason"] = "accepted"
        return proposed, diagnostic
    except ValidationError as exc:
        diagnostic.update(
            reason="schema", errors=[(list(e["loc"]), e["type"]) for e in exc.errors()]
        )
    except MODEL_ERRORS as exc:
        diagnostic.update(
            reason="transport" if not isinstance(exc, ValueError) else "model_error",
            error=type(exc).__name__,
        )
    return None, diagnostic


def relative_changes(draft):
    results = []
    for diff in draft["differences"]:
        a, b = diff["left"], diff["right"]
        if diff["unit"] != "USD":
            continue
        base = draft["claims"][b]["value"]
        value = None
        if base > 0:
            value = (Decimal(100) * diff["value"] / base).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        results.append({"left": a, "right": b, "percent": value})
    return results


def verify_relative(draft, results):
    """Cross-check percentages from observation pairs, without using computed differences."""
    expected = []
    for delta in draft["differences"]:
        if delta["unit"] != "USD":
            continue
        left, right = delta["left"], delta["right"]
        value = draft["claims"][left]["value"]
        base = draft["claims"][right]["value"]
        percent = None
        if base > 0:
            percent = ((value - base) * 100 / base).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        expected.append({"left": left, "right": right, "percent": percent})
    return results == expected


def choices(draft, relative):
    """Each allowed sentence maps to exactly one observation or comparison."""
    options = {}
    claims = draft["claims"]
    for key, row in claims.items():
        name = row["issuer"]
        metric = row["metric"].replace("_", " ")
        amount = f"{row['value']:,} {row['unit']}"
        period = row["period"]
        tail = f"({row['decision']}) [{key}]."
        options[key] = {
            "company": f"{name} had {metric} of {amount} for {period} {tail}",
            "period": f"For {period}, {name}’s {metric} was {amount} {tail}",
        }
    percentages = {(r["left"], r["right"]): r["percent"] for r in relative}
    for i, d in enumerate(draft["differences"], 1):
        a, b = d["left"], d["right"]
        row = claims[a]
        x, y = row["issuer"], claims[b]["issuer"]
        metric = row["metric"].replace("_", " ")
        value = d["value"]
        direction = "higher" if value > 0 else "lower" if value < 0 else "equal"
        amount = f"{abs(value):,} {d['unit']}"
        phrase = f"{amount} {direction} than" if value else "equal to"
        extra = ""
        if (a, b) in percentages:
            pct = percentages[a, b]
            extra = (
                f" ({pct:+.2f}% relative to {y})"
                if pct is not None
                else " (relative change withheld for a nonpositive baseline)"
            )
        suffix = f"{extra} [{a}, {b}]."
        options[f"D{i}"] = {
            direction: f"For {row['period']}, {x}’s {metric} was {phrase} {y}’s{suffix}",
            "difference": f"The {row['metric'].replace('_', ' ')} difference for {row['period']}, "
            f"{x} minus {y}, was {value:,} {d['unit']}{suffix}",
        }
    return options


def compose(options, proposal):
    remaining = set(options)
    text = []
    for item in proposal:
        key, sep, style = item.partition(" ")
        if not sep or key not in remaining or style not in options[key]:
            raise ValueError("Unknown, repeated or unsupported sentence")
        text.append(options[key][style])
        remaining.remove(key)
    if remaining:
        raise ValueError("Missing evidence or comparison")
    return text


def build_system(root, *, team=None, planner=None, writer=None, public_replay=None):
    if team is None:
        team = build_team(root)
    if planner is None:
        planner = local("qwen3:4b", Analysis)
    if writer is None:
        writer = local("qwen3:8b", Outline)

    def plan(s):
        jobs, _ = authorized(s["question"], s["cutoff"])
        expected = steps(jobs)
        if not jobs:
            return {
                "plan": [],
                "planning": "clarify",
                "planner_diagnostic": {"attempted": False, "reason": "clarify"},
            }
        if all(x["operation"] == "lookup" for x in expected):
            return {
                "plan": expected,
                "planning": "direct lookup",
                "planner_diagnostic": {"attempted": False, "reason": "lookup_only"},
            }
        required = [{k: step[k] for k in Request.model_fields} for step in expected]

        def check(p):
            if len(p["tasks"]) != len(required):
                return "task_count"
            for index, (task, target) in enumerate(zip(p["tasks"], required, strict=True)):
                for field in target:
                    if task[field] != target[field]:
                        return f"task_{index + 1}_{field}_mismatch"
            return ""

        proposal, details = plan_with_diagnostics(
            planner,
            Analysis,
            "Plan one task per clause and metric. Copy the integer clause identifiers, metric names "
            "and issuer order. Use difference for multiple issuers within a clause, lookup otherwise. "
            "Do not supply financial values or conclusions.",
            {
                "question": s["question"],
                "assignments": [
                    {
                        "issuer": j.issuer,
                        "clause": j.clause,
                        "metrics": [
                            m + ("_percent_change" if j.scope.cadence else "")
                            for m in j.scope.metrics
                        ],
                    }
                    for j in jobs.values()
                ],
            },
            required,
            check,
        )
        if proposal is None:
            return {
                "plan": expected,
                "planning": "grounded fallback",
                "planner_diagnostic": details,
            }
        return {
            "plan": [
                {**step, **task} for step, task in zip(expected, proposal["tasks"], strict=True)
            ],
            "planning": "qwen3:4b",
            "planner_diagnostic": details,
        }

    def calculate(s):
        try:
            draft = execute(s["plan"], s["package"]["findings"])
            return {"draft": draft, "relative": relative_changes(draft)}
        except (ValueError, TypeError, KeyError, ArithmeticError, AttributeError):
            return {"draft": {}, "relative": []}

    def write(s):
        options = choices(s["draft"], s["relative"])
        menu = {
            f"{key} {style}": text
            for key, styles in options.items()
            for style, text in styles.items()
        }
        example = [f"{key} {next(iter(options[key]))}" for key in sorted(options)]
        model = writer
        if isinstance(writer, ChatOllama):
            schema = Outline.model_json_schema()
            schema["properties"]["sentences"].update(
                minItems=len(options),
                maxItems=len(options),
                items={"type": "string", "enum": list(menu)},
            )
            model = writer.model_copy(update={"format": schema})
        try:
            answer = ask(
                model,
                Outline,
                "Write a brief by selecting and ordering one sentence per ID. "
                "Use exactly one key per ID. Lead with comparisons only when supplied. "
                "Choose a wording for each ID from the menu. Return JSON only.",
                {
                    "menu": menu,
                    "required_ids": sorted(options),
                    "valid_format": {"sentences": example},
                    "feedback": s.get("feedback", ""),
                },
            )
            proposal = answer.sentences
        except MODEL_ERRORS:
            proposal = []
        return {"proposal": proposal, "attempts": s["attempts"] + 1}

    def check(s):
        try:
            review = (
                validate(root, s, public_replay=public_replay)
                if public_replay
                else validate(root, s)
            )
            if not verify_relative(s["draft"], s["relative"]):
                raise ValueError("Relative result mismatch")
        except Exception as exc:  # noqa: BLE001 - never release an unverified draft
            return {
                "verdict": "reject",
                "review": {
                    "status": "blocked",
                    "checked": 0,
                    "error": type(exc).__name__,
                    "reason": "Financial evidence could not be verified.",
                },
            }
        if review["status"] in {"clarify", "withheld"}:
            return {
                "review": review,
                "verdict": "clarify" if review["status"] == "clarify" else "reject",
            }
        try:
            compose(choices(s["draft"], s["relative"]), s["proposal"])
        except ValueError as exc:
            if s["attempts"] < 2:
                return {"review": review, "verdict": "correct", "feedback": str(exc)}
            return {
                "verdict": "reject",
                "review": {
                    "status": "blocked",
                    "checked": review["checked"],
                    "reason": "The report writer could not produce a verified summary.",
                },
            }
        return {
            "review": review,
            "verdict": "partial" if review["status"] == "partial" else "approve",
        }

    def release(s):
        lines = compose(choices(s["draft"], s["relative"]), s["proposal"])
        audit = render(s).splitlines()
        return {"report": "\n".join([audit[0], *lines, "", "Evidence and limitations", *audit[1:]])}

    graph = StateGraph(SystemState)
    graph.add_node("research", team)
    graph.add_node("planner", plan)
    graph.add_node("executor", calculate)
    graph.add_node("writer", write)
    graph.add_node("validator", check)
    graph.add_node(
        "correction", lambda s: {"feedback": s["feedback"] + ". Select one exact key per ID."}
    )
    for node in ["approve", "partial"]:
        graph.add_node(node, release)
    for node in ["reject", "clarify"]:
        graph.add_node(node, lambda s: {"report": render(s)})
    graph.add_edge(START, "research")
    graph.add_edge("research", "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges(
        "executor",
        lambda s: "writer" if s["draft"].get("claims") else "validator",
        ["writer", "validator"],
    )
    graph.add_edge("writer", "validator")
    graph.add_conditional_edges(
        "validator",
        lambda s: s["verdict"],
        {"correct": "correction", **{k: k for k in ("approve", "partial", "reject", "clarify")}},
    )
    graph.add_edge("correction", "writer")
    for node in ("approve", "partial", "reject", "clarify"):
        graph.add_edge(node, END)
    return graph.compile()


def run_system(graph, question, cutoff=date(2025, 6, 1)):
    """Only report is for presentation. Keep the working state and spans local."""
    trace = FinancialTrace()
    with tracing_context(enabled=False):
        state = graph.invoke(
            {"question": question, "cutoff": cutoff, "findings": {}, "attempts": 0},
            config={
                "callbacks": [trace],
                "max_concurrency": 4,
                "recursion_limit": 32,
                "run_name": "financial_research",
            },
        )
    spans = trace.export()
    parents = {item["id"]: item["name"] for item in spans}
    for span in spans:
        if span["type"] == "llm":
            span["role"] = parents.get(span["parent"], "local_selection")
    spans[0].update(
        planner_reason=state["planner_diagnostic"]["reason"],
        status=state["review"]["status"],
        writer_attempts=state["attempts"],
        paid_api_usd=0,
    )
    return state, spans
