"""LangGraph financial supervisor, parallel LangChain specialists and a validated report."""

import re
from datetime import date
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from langsmith import tracing_context

from nvda_ai.agents.specialists.financial import Assignment, Finding, specialist
from nvda_ai.observability.local_trace import LocalTrace
from nvda_ai.rag.retrieval.intent import ALIASES


def merge(left, right):
    if left.keys() & right.keys():
        raise ValueError("Duplicate issuer result")
    return {**left, **right}


class State(TypedDict, total=False):
    question: str
    cutoff: date
    policy: str
    jobs: list[Assignment]
    findings: Annotated[dict[str, Finding], merge]
    plan: dict
    draft: dict
    report: dict


def supervise(state):
    question = state["question"]
    issuers = [
        t
        for t, pat in ALIASES.items()
        if re.search(r"\b(?:" + pat + r")\b", question, re.IGNORECASE)
    ]
    if not issuers:
        return {"jobs": []}
    lookup = "|".join(ALIASES[t] for t in issuers)
    scope = re.sub(
        r"\b(?:" + lookup + r"|compare|versus|vs)\b|,", " ", question, flags=re.IGNORECASE
    )
    scope = re.sub(r"^(?:\s*and\b)+|(?:\band\s*)+$", "", scope, flags=re.IGNORECASE)
    scope = " ".join(scope.split())
    return {
        "jobs": [
            Assignment(
                issuer=t, question=f"{t} {scope}", cutoff=state["cutoff"], policy=state["policy"]
            )
            for t in issuers
        ]
    }


def dispatch(state):
    return [Send("specialist", {"job": j}) for j in state["jobs"]] or "collect"


def collect(state):
    if set(state["findings"]) != {j.issuer for j in state["jobs"]}:
        raise ValueError("Incomplete fan-in")
    return {"plan": {"issuers": [j.issuer for j in state["jobs"]]}}


def planner(state):
    issuers = state["plan"]["issuers"]
    findings = state["findings"]
    metrics = sorted({c.metric for f in findings.values() for c in f.claims})
    comparable = []
    for metric in metrics:
        group = [c for t in issuers for c in findings[t].claims if c.metric == metric]
        if (
            len(issuers) > 1
            and len(group) == len(issuers)
            and {c.issuer for c in group} == set(issuers)
            and len({(c.period, c.unit, c.basis, c.snapshot) for c in group}) == 1
            and group[0].basis
            and all(findings[t].status == "supported" for t in issuers)
        ):
            comparable.append(metric)
    return {"plan": {"issuers": issuers, "metrics": metrics, "compare": comparable}}


def execute(state):
    plan = state["plan"]
    findings = state["findings"]
    claims = [c for t in plan["issuers"] for c in findings[t].claims]
    comparisons = []
    for metric in plan["compare"]:
        group = [c for c in claims if c.metric == metric]
        anchor = group[0]
        for other in group[1:]:
            comparisons.append(
                {
                    "metric": metric,
                    "left": anchor.issuer,
                    "right": other.issuer,
                    "difference": anchor.value - other.value,
                    "unit": "percentage points" if anchor.unit == "%" else anchor.unit,
                    "period": anchor.period,
                    "inputs": [anchor.artifact, other.artifact],
                }
            )
    return {"draft": {"claims": claims, "comparisons": comparisons}}


def validate(state):
    draft = state["draft"]
    findings = state["findings"]
    plan = state["plan"]
    expected = [c for t in plan["issuers"] for c in findings[t].claims]
    if draft["claims"] != expected or plan != planner(state)["plan"]:
        raise ValueError("Unsupported report claims")
    pairs = [(m, plan["issuers"][0], t) for m in plan["compare"] for t in plan["issuers"][1:]]
    if [(x["metric"], x["left"], x["right"]) for x in draft["comparisons"]] != pairs:
        raise ValueError("Unsupported comparison")
    for x in draft["comparisons"]:
        a, b = [
            next(c for c in findings[x[k]].claims if c.metric == x["metric"])
            for k in ("left", "right")
        ]
        if (
            x["difference"] != a.value - b.value
            or x["period"] != a.period
            or a.period != b.period
            or x["inputs"] != [a.artifact, b.artifact]
            or x["unit"] != ("percentage points" if a.unit == "%" else a.unit)
        ):
            raise ValueError("Comparison failed independent check")
    status = "supported"
    if not findings or all(f.status == "clarify" for f in findings.values()):
        status = "clarify"
    elif not expected:
        status = (
            "conflict" if any(f.status == "conflict" for f in findings.values()) else "insufficient"
        )
    elif any(f.status != "supported" for f in findings.values()) or (
        len(findings) > 1 and plan["metrics"] != plan["compare"]
    ):
        status = "partial"
    lines = ["Fictional demo data, USD unless indicated."]
    for c in expected:
        lines.append(f"{c.issuer} {c.metric} ({c.period}) = {c.value} {c.unit} [{c.decision}]")
    for x in draft["comparisons"]:
        lines.append(
            f"{x['metric']} · {x['left']} minus {x['right']} = {x['difference']} {x['unit']}"
        )
    for issuer in plan["issuers"]:
        f = findings[issuer]
        for gap in f.gaps + f.limitations:
            lines.append(f"{issuer} · {gap}")
    if status == "partial":
        lines.append("Incomplete or incomparable inputs. Affected comparisons withheld.")
    if status == "clarify":
        lines.append("Specify a supported issuer, financial metric and period.")
    return {
        "report": {
            "status": status,
            "summary": "\n".join(lines),
            "rows": [c.model_dump() for c in expected],
            "comparisons": draft["comparisons"],
            "issuer_status": {t: findings[t].status for t in plan["issuers"]},
            "mode": "DEMO",
            "paid_api_usd": 0,
        }
    }


def build_team(root, worker=specialist):
    def run_job(payload):
        job = payload["job"]
        finding = worker(root, job)
        if finding.issuer != job.issuer:
            raise ValueError("Misrouted specialist")
        return {"findings": {job.issuer: finding}}

    graph = StateGraph(State)
    for name, fn in [
        ("supervisor", supervise),
        ("specialist", run_job),
        ("collect", collect),
        ("planner", planner),
        ("executor", execute),
        ("validator", validate),
    ]:
        graph.add_node(name, fn)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", dispatch, ["specialist", "collect"])
    for a, b in [
        ("specialist", "collect"),
        ("collect", "planner"),
        ("planner", "executor"),
        ("executor", "validator"),
        ("validator", END),
    ]:
        graph.add_edge(a, b)
    return graph.compile()


def analyze(team, question, cutoff: date, *, policy="enhanced", parallel=True):
    trace = LocalTrace()
    # Local callback owns the RunTrees. Do not honor ambient hosted tracing settings.
    with tracing_context(enabled=False):
        state = team.invoke(
            {"question": question, "cutoff": cutoff, "policy": policy, "findings": {}},
            config={
                "callbacks": [trace],
                "max_concurrency": 4 if parallel else 1,
                "run_name": "financial_team",
            },
        )
    return state["report"], trace.export()
