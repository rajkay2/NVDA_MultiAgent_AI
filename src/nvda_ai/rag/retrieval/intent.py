"""Deterministic research routing. Only approved metrics reach the SQL layer."""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Issuer = Literal["NVDA", "AMD", "GOOGL", "ARM"]
Mode = Literal["DEMO", "PUBLIC_DOCUMENTS", "LOCAL_RESEARCH", "DIAGNOSTIC"]
Policy = Literal["standard", "strict", "diagnostic"]

ALIASES = {
    "NVDA": r"nvda|nvidia",
    "AMD": r"amd|advanced micro devices",
    "GOOGL": r"alphabet|googl|google",
    "ARM": r"arm(?: holdings)?",
}


class Metric(BaseModel):
    model_config = ConfigDict(frozen=True)
    pattern: str
    inputs: tuple[str, ...]
    operation: Literal["flow", "balance", "ratio", "difference", "growth"] = "flow"

    @property
    def unit(self):
        return "%" if self.operation in {"ratio", "growth"} else "USD"


RD = r"(?:r\s*&\s*d|research and development)"
# Match composite names before their components.
REGISTRY = {
    "rd_intensity": Metric(
        pattern=RD + r" (?:intensity|as (?:a )?(?:percentage|percent) of (?:revenue|sales))",
        inputs=("research_and_development", "revenue"),
        operation="ratio",
    ),
    "gross_margin": Metric(
        pattern=r"gross (?:margin|profitability)",
        inputs=("gross_profit", "revenue"),
        operation="ratio",
    ),
    "operating_margin": Metric(
        pattern=r"operating (?:margin|profitability)",
        inputs=("operating_income", "revenue"),
        operation="ratio",
    ),
    "free_cash_flow": Metric(
        pattern=r"free cash flow|fcf",
        inputs=("operating_cash_flow", "capex"),
        operation="difference",
    ),
    "revenue_growth": Metric(
        pattern=r"(?:revenue|sales) (?:yoy )?growth|(?:yoy )?growth in (?:revenue|sales)",
        inputs=("revenue",),
        operation="growth",
    ),
    "inventory": Metric(pattern="inventory", inputs=("inventory",), operation="balance"),
}
for name, pattern in {
    "revenue": "revenue|sales|turnover|top line",
    "research_and_development": RD + r"(?: expenditure| spending)?",
    "gross_profit": "gross profit",
    "operating_income": "operating income|operating profit",
    "net_income": "net income|earnings|bottom line",
    "operating_cash_flow": "operating cash flow|cash from operations",
    "capex": "capex|capital expenditures?",
}.items():
    REGISTRY[name] = Metric(pattern=pattern, inputs=(name,))


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    question: str
    cutoff: date
    route: Literal["financial", "mixed", "document", "clarify"]
    issuers: tuple[Issuer, ...]
    metrics: tuple[str, ...]
    period: Literal["annual", "quarter", "ttm"] = "annual"
    year: int | None = None
    quarter: int | None = Field(None, ge=1, le=4)
    count: int = Field(1, ge=1, le=20)
    alignment: Literal["fiscal", "calendar", "exact"] = "fiscal"
    start: date | None = None
    end: date | None = None
    policy: Policy = "standard"
    topics: tuple[str, ...] = ()
    issue: str = ""

    @model_validator(mode="after")
    def validate_scope(self):
        if set(self.metrics) - REGISTRY.keys():
            raise ValueError("Unsupported metric")
        if self.route in ("financial", "mixed") and (
            not self.issuers or not self.metrics or self.issue
        ):
            raise ValueError("Incomplete financial scope")
        if self.alignment == "exact":
            if (
                not self.start
                or not self.end
                or not self.start <= self.end <= self.cutoff
                or self.count != 1
                or self.year
                or self.quarter
            ):
                raise ValueError("Exact requests require one explicit interval ending by cutoff")
        elif self.start or self.end:
            raise ValueError("Select exact alignment for explicit dates")
        if self.period == "annual" and self.quarter:
            raise ValueError("Unexpected quarter")
        if self.period == "ttm" and "inventory" in self.metrics and self.route != "clarify":
            raise ValueError("Cannot aggregate a point-in-time balance")
        return self


def plan(question: str, cutoff: date, **options) -> Request:
    text = question.lower().replace("’", "'")

    def has(pattern):
        return re.search(r"\b(?:" + pattern + r")\b", text)

    issuers = tuple(k for k, v in ALIASES.items() if has(v))
    metrics = []
    rest = text
    for name, m in REGISTRY.items():
        rest, n = re.subn(r"\b(?:" + m.pattern + r")\b", " ", rest)
        if n:
            metrics.append(name)
    topics = tuple(
        dict.fromkeys(
            re.findall(
                r"\b(?:mi\d+\w*|b\d+\w*|rocm|cuda|instinct|blackwell|ironwood|neoverse|oci|oracle|aws|azure|gcp|pricing|price|discount|royalty|shipment[s]?|volume|adoption|roadmap|strategy|product[s]?|accelerators?)\b",
                text,
            )
        )
    )
    years = set(re.findall(r"\b(?:fy\s*|cy\s*)?((?:19|20)\d{2})\b", text))
    quarters = set(re.findall(r"\bq([1-4])\b", text))
    history = has(
        r"(?:past|last|latest|previous)\s+(\d+|two|three|four|five|eight)\s+(years?|quarters?)"
    )
    count = 1
    if history:
        token = history[1]
        count = (
            int(token)
            if token.isdigit()
            else {"two": 2, "three": 3, "four": 4, "five": 5, "eight": 8}[token]
        )
    ttm = has(r"ttm|(?:last|trailing) (?:12|twelve)[ -]months?")
    period = "ttm" if ttm else "quarter" if quarters or has("quarterly|quarters?") else "annual"
    issue = ""
    if len(years) > 1 or len(quarters) > 1 or has("q[05-9]|q[0-9]{2,}|fy[0-9]{2}"):
        issue = "Specify one ending period and a history length"
    elif has("qoq|quarter over quarter|quarter-over-quarter|cagr|ytd|year to date"):
        issue = "Unsupported change or cumulative basis"
    elif has(r"as of|\d{4}-\d\d-\d\d"):
        issue = "Pass the as-of date as cutoff separately"
    elif metrics and not issuers:
        issue = "Specify a supported issuer"
    elif (
        metrics
        and has(
            "per share|segment|data center|mi[0-9]+[a-z]*|b[0-9]+[a-z]*|blackwell|ironwood|instinct|neoverse"
        )
        and not (
            has("roadmap|adoption|strategy|support")
            and set(metrics) <= {"research_and_development", "rd_intensity"}
        )
    ):
        issue = "Product, segment and per-share figures require a separate evidence source"
    elif "inventory" in metrics and ttm:
        issue = "Inventory is a balance and cannot be summed over a TTM window"
    elif not metrics and not topics:
        issue = "No recognized metric or research topic"
    route = (
        "clarify"
        if issue
        else "mixed"
        if metrics and topics
        else "financial"
        if metrics
        else "document"
    )
    fields = {
        "year": int(next(iter(years))) if len(years) == 1 else None,
        "quarter": int(next(iter(quarters))) if len(quarters) == 1 else None,
        "count": count,
        "period": period,
        "alignment": "calendar" if has(r"calendar|cy\s*\d{4}") else "fiscal",
    }
    fields.update(options)
    return Request(
        question=question,
        cutoff=cutoff,
        issuers=issuers,
        metrics=tuple(metrics),
        route=route,
        topics=topics,
        issue=issue,
        **fields,
    )
