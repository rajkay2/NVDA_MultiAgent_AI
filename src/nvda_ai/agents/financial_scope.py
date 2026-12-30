"""Ground a bounded consolidated financial request before granting tool access."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from nvda_ai.rag.retrieval.intent import ALIASES, REGISTRY, Issuer
from nvda_ai.rag.retrieval.research_plan import financial_intent

LOOKUP = "get_financial_metric"
HISTORY = "get_financial_history"
GROWTH = "calculate_growth"
RATIO = "calculate_financial_ratio"
TTM = "calculate_ttm"
VERIFY = "verify_financial_evidence"
LABELS = {"rd_intensity": "R&D intensity", "research_and_development": "research and development"}


class Inputs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    issuer: Issuer
    metric: str
    period: str

    @model_validator(mode="after")
    def valid(self):
        if self.metric not in REGISTRY or not re.fullmatch(r"(Q[1-4] )?FY20\d\d", self.period):
            raise ValueError("Unsupported metric or fiscal period")
        return self


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    issuers: tuple[Issuer, ...]
    metrics: tuple[str, ...]
    period: str
    action: Literal["lookup", "compare"]
    count: int = 1
    cadence: Literal["YoY", "QoQ"] | None = None
    ttm: bool = False

    @model_validator(mode="after")
    def valid(self):
        for group in [self.issuers, self.metrics]:
            if not group or len(group) != len(set(group)):
                raise ValueError("Specify distinct issuers and metrics")
        if (len(self.issuers) > 1) != (self.action == "compare"):
            raise ValueError("Invalid comparison scope")
        if len(self.issuers) * len(self.metrics) > 4 or not 1 <= self.count <= 8:
            raise ValueError("Limit the request to four tasks and eight quarters")
        if sum([self.ttm, self.count > 1, bool(self.cadence)]) > 1:
            raise ValueError("Choose one window or change measure")
        if (self.ttm or self.count > 1 or self.cadence == "QoQ") and not self.period.startswith(
            "Q"
        ):
            raise ValueError("Specify an ending fiscal quarter")
        for job in self.jobs():
            kind = REGISTRY[job.metric].operation
            if kind == "growth" or ((self.ttm or self.cadence) and kind != "flow"):
                raise ValueError("Select a flow for growth or TTM")
        return self

    def jobs(self):
        return [
            Inputs(issuer=i, metric=m, period=self.period)
            for i in self.issuers
            for m in self.metrics
        ]

    def tool(self, job):
        if self.ttm:
            return TTM
        if self.cadence:
            return GROWTH
        if self.count > 1:
            return HISTORY
        return RATIO if REGISTRY[job.metric].operation == "ratio" else LOOKUP

    def query(self, job):
        metric = LABELS.get(job.metric, job.metric.replace("_", " "))
        window = (
            "TTM " if self.ttm else f"last {self.count} quarters ending " if self.count > 1 else ""
        )
        change = f" percentage change {self.cadence}" if self.cadence else ""
        return f"{job.issuer} {window}{job.period} {metric}{change}"


def ground(question, cutoff):
    s = question.lower().replace("’", "'").replace("as a share of", "as a percentage of")
    s = re.sub(r"fiscal year (\d{4})", r"fy\1", s)
    for n, ordinal in enumerate(["first", "second", "third", "fourth"], 1):
        s = re.sub(ordinal + r" quarter of (?:fiscal |fy)(\d{4})", rf"q{n} fy\1", s)
    mentions = [
        (x.start(), i)
        for i, pattern in ALIASES.items()
        for x in re.finditer(r"\b(?:" + pattern + r")\b", s)
    ]
    issuers = tuple(i for _, i in sorted(mentions))
    if not issuers:
        return None, "Which company should I research?"
    if len(set(issuers)) != len(issuers):
        return None, "Specify each issuer once."
    if not re.search(r"\b(?:fy\s*)?20\d\d\b", s):
        return None, "Which fiscal year or quarter should I use?"
    if re.search(r"\b(compare|vs|versus)\b", s) and len(issuers) < 2:
        return None, "Which other company should I compare?"
    if re.search(r"\bgrowth\b", s) and not re.search(
        r"\b(yoy|qoq|year.over.year|quarter.over.quarter)\b", s
    ):
        return None, "Choose YoY or QoQ growth."
    if re.search(r"\b(last|past|previous|latest)\b", s) and not re.search(
        r"\b(last|past|previous|latest) (\d+|two|three|four|five|eight) (fiscal )?quarters\b", s
    ):
        return None, "Specify an explicit quarterly history window."
    try:
        req, op, cadence, issue = financial_intent(s, cutoff, "standard")
        if (
            issue
            or not req
            or req.route != "financial"
            or not req.year
            or req.alignment != "fiscal"
            or op not in {None, "percent"}
        ):
            return None, issue or "Specify a supported consolidated fiscal metric and period."
        if set(issuers) != set(req.issuers) or (req.period == "quarter" and not req.quarter):
            return None, "Specify one ending fiscal period and recognized issuers."
        remaining = s
        for metric in req.metrics:
            pattern = REGISTRY[metric].pattern
            remaining, n = re.subn(r"\b(?:" + pattern + r")\b", " ", remaining)
            if n > 1:
                return None, "Specify each metric once."
        period = (f"Q{req.quarter} " if req.quarter else "") + f"FY{req.year}"
        return Scope(
            issuers=issuers,
            metrics=req.metrics,
            period=period,
            action="compare" if len(issuers) > 1 else "lookup",
            count=1 if cadence else req.count,
            cadence=cadence,
            ttm=req.period == "ttm",
        ), ""
    except ValueError:
        return None, "Specify one supported fiscal window and distinct financial measures."
