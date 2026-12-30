"""Bounded company agents with read-only financial tools and local audit replay."""

from datetime import date
from decimal import Decimal
from threading import Lock
from types import SimpleNamespace
from typing import Literal

from langchain.tools import tool
from pydantic import BaseModel, ConfigDict

from nvda_ai.rag.retrieval.commercial_search import CommercialSearch
from nvda_ai.rag.retrieval.commercial_validation import research
from nvda_ai.rag.retrieval.facets import plan_question

_filing_lock = Lock()


class FilingSearch:
    """Keep shared on-disk Chroma index setup and model loading single-writer."""

    def __init__(self, root):
        self.root = root
        self.before = []

    def search(self, plan, corpus):
        with _filing_lock:
            library = CommercialSearch(self.root)
            result = library.search(plan, corpus)
            self.before.extend(library.before)
            return result


class Assignment(BaseModel):
    model_config = ConfigDict(frozen=True)
    issuer: Literal["NVDA", "GOOGL", "AMD", "ARM"]
    question: str
    cutoff: date
    policy: Literal["standard", "enhanced", "strict", "diagnostic"] = "enhanced"


class Claim(BaseModel):
    issuer: str
    metric: str
    unit: str
    value: Decimal
    period: str
    basis: tuple[str, ...]
    decision: Literal["eligible", "qualified"]
    citations: list[dict]
    snapshot: str
    artifact: str


class Finding(BaseModel):
    issuer: str
    status: str
    claims: list[Claim]
    gaps: list[str]
    limitations: list[str]


def specialist(root, job):
    """The tool closure restricts each invocation to one issuer, cutoff and policy."""

    @tool
    def financial_lookup(question: str) -> dict:
        """Read a single company's demo financial facts, replay and verify the evidence."""
        plan = plan_question(question, job.cutoff)
        if (
            len(plan.plans) != 1
            or plan.plans[0].issue
            or not plan.plans[0].financial
            or tuple(plan.plans[0].financial.issuers) != (job.issuer,)
        ):
            return Finding(
                issuer=job.issuer,
                status="clarify",
                claims=[],
                gaps=["Specify one supported financial metric and period per task"],
                limitations=[],
            ).model_dump()
        # No encoder is needed on a SQL-only route. Each filing search owns its ranking trace.
        lib = FilingSearch(root) if plan.plans[0].documents else SimpleNamespace(before=[])
        r, t = research(root, question, job.cutoff, "DEMO", lib, policy=job.policy)
        claims = []
        for row in r["rows"]:
            graph = t["graphs"][row["branch"]]
            sources = row["citations"]
            if (
                graph["state"] != "reproduced"
                or row["issuer"] != job.issuer
                or not sources
                or any(
                    s["ticker"] != job.issuer
                    or not s["source_url"]
                    or max(s["filed"], s["period_end"]) > job.cutoff
                    for s in sources
                )
            ):
                raise ValueError("Invalid financial lineage")
            basis = tuple(sorted({s["accounting_basis"] for s in sources if s["role"] == "input"}))
            claims.append(Claim(**{**row, "basis": basis, "artifact": graph["artifact"]}))
        return Finding(
            issuer=job.issuer,
            status=r["support"],
            claims=claims,
            gaps=r["gaps"],
            limitations=r["limitations"],
        ).model_dump()

    try:
        response = financial_lookup.invoke(
            {"question": job.question}, config={"metadata": {"issuer": job.issuer}}
        )
        return Finding.model_validate(response)
    except Exception as exc:  # noqa: BLE001 - isolate failures at the agent boundary
        # Isolate one failed branch without putting raw exception text in a report.
        return Finding(
            issuer=job.issuer, status="failed", claims=[], gaps=[type(exc).__name__], limitations=[]
        )
