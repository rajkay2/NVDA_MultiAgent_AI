"""Separate the reporting window, document publication year and common knowledge cutoff."""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .intent import REGISTRY, Mode, Policy
from .validated_financial import Intent, interpret


class ResearchPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    question: str
    cutoff: date
    mode: Mode
    financial: Intent | None = None
    documents: str = ""
    publication_year: int | None = Field(None, ge=1900, le=2100)
    strategy: Literal["F", "Protected", "BM25-clean", "MMR"] = "F"
    change: Literal["absolute", "percent", "comparison"] | None = None
    cadence: Literal["QoQ", "YoY"] | None = None
    issue: str = ""
    version: str | None = None

    @model_validator(mode="after")
    def validate_plan(self):
        if self.financial and self.financial.cutoff != self.cutoff:
            raise ValueError("One cutoff required across both branches")
        if self.mode == "DIAGNOSTIC" and not self.version:
            raise ValueError("Pin a diagnostic snapshot")
        if bool(self.change) != bool(self.cadence):
            raise ValueError("A change needs a comparison period")
        return self


def financial_intent(text, cutoff, policy):
    """Bounded language. Reject uncertain temporal instructions before querying DuckDB."""
    s = re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip()
    if re.search(r"\d{4}-\d{2}-\d{2}", text):
        return None, None, None, "Use the structured cutoff and fiscal period"
    s = re.sub(r"\b(?:last|trailing) (?:twelve|12) months?\b", "ttm", s)
    if re.search(
        r"\b(?:months?|weeks?|days?|monthly|weekly|ytd|cagr|half|h[12]|since|through|between|as of)\b",
        s,
    ):
        return None, None, None, "Unsupported time window. Specify quarters, fiscal years or TTM"
    yoy = r"\b(?:yoy|year over year|(?:vs\.?|versus|compared (?:to|with)) (?:the )?(?:same quarter (?:of )?)?(?:last|previous|prior) year|year earlier)\b"
    qoq = r"\b(?:qoq|quarter over quarter|(?:vs\.?|versus|compared (?:to|with)) (?:the )?(?:last|previous|prior) quarter)\b"
    annual, quarterly = bool(re.search(yoy, s)), bool(re.search(qoq, s))
    percent = (
        bool(re.search(r"\b(?:percent(?:age)?|growth)\b|%", s)) and "as a percentage of" not in s
    )
    absolute = bool(re.search(r"\b(?:absolute|dollar)\b", s))
    change = bool(re.search(r"\b(?:change|increase|decrease|difference|growth)\b", s))
    if annual and quarterly or absolute and percent:
        return None, None, None, "Choose a single cadence and change measure"
    if change and not (annual or quarterly) and "growth" in s:
        annual = True
    if (change or absolute) and not (annual or quarterly):
        return None, None, None, "Specify QoQ or YoY and absolute or percentage change"
    if change and not (absolute or percent):
        return None, None, None, "Specify absolute or percentage change"
    if not (annual or quarterly):
        if re.search(
            r"\b(?:vs|versus|compared|prior|previous|last|past)\b",
            re.sub(
                r"\b(?:last|past|previous|prior) (?:\d+|[a-z]+) (?:fiscal )?(?:quarters|years)\b",
                "",
                s,
            ),
        ) and not re.search(
            r"\b(?:amd|nvda|nvidia|arm|google|googl|alphabet) (?:vs|versus) (?:amd|nvda|nvidia|arm|google|googl|alphabet)\b",
            s,
        ):
            return None, None, None, "Specify the comparison period explicitly"
        if re.search(r"\b\d+\s+(?:quarters?|years?)\b", s) and not re.search(
            r"\b(?:last|past|previous|prior|recent|latest)\s+\d+\s+(?:quarters?|years?)\b", s
        ):
            return None, None, None, "Specify a supported rolling window"
        intent = interpret(text, cutoff, policy=policy)
        return intent, None, None, intent.issue
    cadence = "QoQ" if quarterly else "YoY"
    operation = "absolute" if absolute else "percent" if percent else "comparison"
    s = re.sub(yoy + "|" + qoq, " ", s)
    s = re.sub(
        r"\b(?:absolute|dollar|percent(?:age)?|growth|change|increase|decrease|difference|in)\b|%",
        " ",
        s,
    )
    s = " ".join(s.split())
    if quarterly and re.search(r"\b(?:ttm|annual)\b", s):
        return None, None, None, "QoQ requires two adjacent quarters"
    if quarterly and not re.search(r"\b(?:q[1-4]|quarterly)\b", s):
        if re.search(r"\b(?:ttm|annual|fy\s*\d{4}|\d{4})\b", s):
            return None, None, None, "Select a specific quarter for QoQ"
        s += " quarterly"
    intent = interpret(s, cutoff, policy=policy)
    if (
        intent.issue
        or len(intent.metrics) != 1
        or intent.count != 1
        or len(intent.issuers) != 1
        or REGISTRY[intent.metrics[0]].unit != "USD"
    ):
        return None, None, None, intent.issue or "Choose one issuer, USD metric and ending period"
    return (
        intent.model_copy(
            update={
                "count": 2,
                "window": "rolling" if quarterly else "prior_year",
                "question": text,
            }
        ),
        operation,
        cadence,
        "",
    )


def make_plan(
    question,
    cutoff,
    *,
    mode: Mode = "DEMO",
    documents="",
    publication_year=None,
    strategy=None,
    policy: Policy = "standard",
    version=None,
):
    """Use explicit document text for free-form requests or split a dated roadmap clause."""
    finance = question.strip()
    if not documents:
        parts = re.split(
            r"\s+(?:and|with)\s+(?=(?:(?:FY|CY)?\s*\d{4}\s+)?(?:[\w-]+\s+){0,3}(?:roadmap|announcements?|filings?|adoption)\b)",
            finance,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        if len(parts) == 2 and interpret(parts[0], cutoff).metrics:
            finance, documents = parts
        elif not interpret(finance, cutoff).metrics and not re.search(
            r"\b(?:eps|margin|profit|earnings|sales|growth|qoq|yoy|change)\b",
            finance,
            re.IGNORECASE,
        ):
            finance, documents = "", finance
    issue = ""
    if documents:
        years = set(re.findall(r"\b(?:FY|CY)?((?:19|20)\d{2})\b", documents, re.IGNORECASE))
        if (
            publication_year is None
            and len(years) == 1
            and re.search(r"roadmap|announcement|published|filing", documents, re.IGNORECASE)
        ):
            publication_year = int(next(iter(years)))
        if publication_year and publication_year > cutoff.year:
            issue = "Document publication year exceeds cutoff"
        if len(years) > 1 and not publication_year:
            issue = "Specify one document publication year"
    intent = change = cadence = None
    if finance:
        intent, change, cadence, problem = financial_intent(
            finance, cutoff, "diagnostic" if mode == "DIAGNOSTIC" else policy
        )
        issue = issue or problem
    if not finance and not documents:
        issue = "Specify a research question"
    if not strategy:
        strategy = "Protected" if re.search(r"\b(?:and|both)\b", documents, re.IGNORECASE) else "F"
    return ResearchPlan(
        question=question,
        cutoff=cutoff,
        mode=mode,
        financial=intent,
        documents=documents,
        publication_year=publication_year,
        strategy=strategy,
        change=change,
        cadence=cadence,
        issue=issue,
        version=version,
    )
