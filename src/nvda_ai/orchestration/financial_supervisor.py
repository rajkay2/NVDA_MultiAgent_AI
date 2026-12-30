"""03B. One local supervisor dispatches verified, issuer-bound financial subgraphs."""

import re
from datetime import date
from threading import Lock
from time import perf_counter
from typing import Annotated, TypedDict

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from langsmith import tracing_context
from ollama import ResponseError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nvda_ai.agents.financial_scope import Scope, ground
from nvda_ai.agents.reliable_selector import Selector
from nvda_ai.models.local_finance import chat
from nvda_ai.rag.retrieval.intent import ALIASES, Issuer

from .financial_team import merge
from .reliable_finance import FinancialTrace, evaluate, reliable_graph


class Delegation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    issuer: Issuer
    clause: int = Field(ge=1, le=4)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    assignments: list[Delegation] = Field(min_length=1, max_length=4)


class Job(Delegation):
    question: str
    scope: Scope
    cutoff: date


class State(TypedDict, total=False):
    question: str
    cutoff: date
    jobs: list[Job]
    routing: dict
    findings: Annotated[dict, merge]
    package: dict


class SharedSelector:
    """One CPU inference slot per team. Retrieval and validation remain parallel."""

    def __init__(self, root, lock):
        self.selector = Selector(root)
        self.lock = lock

    def propose(self, *args, **kwargs):
        with self.lock:
            return self.selector.propose(*args, **kwargs)


def authorized(question, cutoff):
    """Check shared scopes or independent semicolon-separated company questions."""
    clauses = [part.strip() for part in question.split(";")]
    if not all(clauses) or len(clauses) > 4:
        return {}, "Specify one to four complete financial requests."
    jobs = {}
    pattern = r"\b(?:" + "|".join(ALIASES.values()) + r")\b"
    for index, text in enumerate(clauses, 1):
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if not matches:
            return {}, "Which company should I research?"
        if len(matches) > 1:
            # Avoid expanding mixed company/metric phrases to an unintended cross product.
            middle = text[matches[0].end() : matches[-1].start()]
            middle = re.sub(pattern, " ", middle, flags=re.IGNORECASE)
            if re.sub(r"\b(and|vs|versus|with)\b|[\s,.&]", "", middle, flags=re.IGNORECASE):
                return (
                    {},
                    "Separate company-specific requests with a semicolon and include each period.",
                )
        elif re.search(r"\b(compare|vs|versus)\b", text, re.IGNORECASE):
            return {}, "Which other company should I compare?"
        names = text[matches[0].start() : matches[-1].end()]
        common = text[: matches[0].start()] + " " + text[matches[-1].end() :]
        common = " ".join(re.sub(r"\bcompare\b|,", " ", common, flags=re.IGNORECASE).split())
        for match in re.finditer(pattern, names, re.IGNORECASE):
            issuer = next(k for k, p in ALIASES.items() if re.fullmatch(p, match[0], re.IGNORECASE))
            if issuer in jobs:
                return {}, "Specify each issuer once."
            local = f"{issuer} {common}"
            scope, reason = ground(local, cutoff)
            if not scope or scope.issuers != (issuer,):
                return {}, reason or "Specify an unambiguous company and period."
            jobs[issuer] = Job(
                issuer=issuer, clause=index, question=local, scope=scope, cutoff=cutoff
            )
    return jobs, ""


def specialist(root, issuer, selector):
    agent = reliable_graph(root, selector=selector)

    def work(job):
        if (
            job.issuer != issuer
            or ground(job.question, job.cutoff)[0] != job.scope
            or job.scope.issuers != (issuer,)
        ):
            raise ValueError("Unexpected specialist scope")
        result = evaluate(agent, job.question, job.cutoff)
        return {
            "report": result["report"],
            "calls": result["calls"],
            "quality": result["outcome"],
            "attempts": result["attempts"],
        }

    return work


def build_team(root, *, supervisor=None, workers=None, grounded_router=False, mode="DEMO"):
    if mode != "DEMO" and (mode != "PUBLIC04" or workers is None):
        raise ValueError("Public research requires dedicated workers")
    lock = Lock()
    if supervisor is None and not grounded_router:
        supervisor = chat("qwen3:4b", False).model_copy(
            update={"format": Plan.model_json_schema(), "num_predict": 192}
        )
    if workers is None:
        selector = SharedSelector(root, lock)
        workers = {issuer: specialist(root, issuer, selector) for issuer in ALIASES}

    def supervise(state):
        allowed, reason = authorized(state["question"], state["cutoff"])
        if reason:
            return {"jobs": [], "routing": {"method": "clarify", "reason": reason}}
        if grounded_router:
            return {"jobs": list(allowed.values()), "routing": {"method": "grounded"}}
        prompt = "Route each named company once to its ticker and the 1-based clause number containing it. One clause may have several companies. Preserve order. Return assignments only. No financial answers."
        numbered = "\n".join(
            f"{i}. {s.strip()}" for i, s in enumerate(state["question"].split(";"), 1)
        )
        try:
            with lock:
                response = supervisor.invoke(
                    [SystemMessage(content=prompt), HumanMessage(content=numbered + " /no_think")]
                )
            plan = Plan.model_validate_json(response.content)
            proposed = [(x.issuer, x.clause) for x in plan.assignments]
            if sorted(proposed) != sorted((x.issuer, x.clause) for x in allowed.values()):
                raise ValueError("Assignment mismatch")
            jobs = [allowed[x.issuer] for x in plan.assignments]
            route = {"method": "model", "tokens": response.response_metadata.get("eval_count")}
        except (
            ValidationError,
            ValueError,
            ConnectionError,
            httpx.HTTPError,
            ResponseError,
            TimeoutError,
        ) as exc:
            jobs = list(allowed.values())
            route = {"method": "grounded fallback", "reason": type(exc).__name__}
        return {"jobs": jobs, "routing": route}

    def dispatch(state):
        return [Send(j.issuer, {"job": j}) for j in state["jobs"]] or "collect"

    def branch(issuer):
        def execute(payload):
            job = payload["job"]
            start = perf_counter()
            try:
                if job.issuer != issuer:
                    raise ValueError("Misrouted company")
                result = workers[issuer](job)
                report = result["report"]
                metrics = {
                    m + ("_percent_change" if job.scope.cadence else "") for m in job.scope.metrics
                }
                if any(r["issuer"] != issuer or r["metric"] not in metrics for r in report["rows"]):
                    raise ValueError("Out-of-scope claim")
                if report["status"] not in {"supported", "partial"} and report["rows"]:
                    raise ValueError("Blocked financial payload")
            except Exception as exc:  # noqa: BLE001 - isolate the failing branch and discard its payload
                result = {
                    "report": {"status": "failed", "rows": [], "summary": "No claims released."},
                    "error": type(exc).__name__,
                    "calls": [],
                    "quality": {},
                    "attempts": [],
                }
            return {
                "findings": {
                    issuer: {**result, "elapsed_ms": round(1000 * (perf_counter() - start), 2)}
                }
            }

        return execute

    def collect(state):
        jobs = sorted(state["jobs"], key=lambda j: j.clause)
        findings = state["findings"]
        if set(findings) != {j.issuer for j in jobs}:
            raise ValueError("Incomplete specialist collection")
        ordered = {j.issuer: findings[j.issuer] for j in jobs}
        statuses = [f["report"]["status"] for f in ordered.values()]
        rows = [r for f in ordered.values() for r in f["report"]["rows"]]
        if not jobs:
            status = "clarify"
        elif all(s == "supported" for s in statuses) and rows:
            status = "supported"
        elif rows:
            status = "partial"
        elif "failed" in statuses:
            status = "failed"
        else:
            status = "conflict" if "conflict" in statuses else "insufficient"
        return {
            "package": {
                "status": status,
                "routing": state["routing"],
                "findings": ordered,
                "assignments": [j.model_dump(mode="json") for j in jobs],
                "rows": rows,
                "mode": mode,
                "paid_api_usd": 0,
            }
        }

    graph = StateGraph(State)
    graph.add_node("supervisor", supervise)
    graph.add_node("collect", collect)
    graph.add_edge(START, "supervisor")
    for issuer in ALIASES:
        graph.add_node(issuer, branch(issuer))
        graph.add_edge(issuer, "collect")
    graph.add_conditional_edges("supervisor", dispatch, [*ALIASES, "collect"])
    graph.add_edge("collect", END)
    return graph.compile()


def research(team, question, cutoff=date(2025, 6, 1)):
    trace = FinancialTrace()
    with tracing_context(enabled=False):
        state = team.invoke(
            {"question": question, "cutoff": cutoff, "findings": {}},
            config={
                "callbacks": [trace],
                "max_concurrency": 4,
                "run_name": "financial_supervisor",
                "recursion_limit": 32,
            },
        )
    package = state["package"]
    spans = trace.export()
    spans[0].update(status=package["status"], companies=len(package["findings"]))
    return package, spans
