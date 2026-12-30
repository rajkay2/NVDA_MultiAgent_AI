"""02C.1A validation layer over the unchanged structured financial retriever."""

import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, Field

from . import financial as base
from .intent import ALIASES, REGISTRY, Mode, Request, plan

Scope = Literal["consolidated", "product", "segment", "per_share", "unknown"]
Capex = Literal["positive_spend", "signed_outflow"]
VERSION = "02C.1A-v1"
NUMBER = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]


class Intent(Request):
    scope: Scope
    window: Literal["rolling", "full_year", "prior_year"] = "rolling"
    capex: Capex = "positive_spend"


def scope_of(text):
    """Unknown qualifiers fail closed. Only recognized consolidated phrasing is eligible."""
    if re.search(r"\b(per share|eps)\b", text):
        return "per_share"
    if re.search(
        r"\b(?:[a-z]{1,6}\d{2,5}[a-z]*|blackwell|hopper|instinct|ironwood|neoverse|ryzen|epyc|gpu|tpu|product|accelerators?)\b",
        re.sub(r"\b[fc]y\d{4}\b", "", text),
    ):
        return "product"
    if re.search(
        r"\b(segment|gaming|data ?cent(?:er|re)|cloud|automotive|embedded|client|geographic|regional|advertising|division|business unit)\b",
        text,
    ):
        return "segment"
    for pattern in [*ALIASES.values(), *(m.pattern for m in REGISTRY.values())]:
        text = re.sub(r"\b(?:" + pattern + r")\b", " ", text)
    text = re.sub(r"\b(?:fy|cy)?\d{4}\b|\bq[1-4]\b|\b\d+\b", " ", text)
    allowed = {
        "what",
        "how",
        "much",
        "was",
        "were",
        "is",
        "are",
        "did",
        "the",
        "a",
        "an",
        "of",
        "for",
        "in",
        "at",
        "to",
        "on",
        "s",
        "show",
        "me",
        "give",
        "get",
        "list",
        "retrieve",
        "report",
        "compare",
        "versus",
        "vs",
        "and",
        "with",
        "between",
        "by",
        "from",
        "over",
        "during",
        "ended",
        "ending",
        "consolidated",
        "company",
        "total",
        "overall",
        "fiscal",
        "year",
        "years",
        "quarter",
        "quarters",
        "annual",
        "annually",
        "quarterly",
        "calendar",
        "latest",
        "previous",
        "past",
        "last",
        "prior",
        "trailing",
        "ttm",
        "months",
        "month",
        "same",
        "compared",
        "earlier",
        "fy",
        "cy",
        "yoy",
        "growth",
        "change",
    }
    return "unknown" if set(re.findall("[a-z]+", text)) - allowed else "consolidated"


def interpret(question, cutoff, *, policy="standard", capex="positive_spend", **options):
    text = question.lower().replace("’", "'").replace("-", " ")
    words = "|".join(NUMBER)
    text = re.sub(
        r"\b(" + words + r")\b(?= (?:fiscal )?(?:quarters?|years?|months?))",
        lambda m: str(NUMBER.index(m[0]) + 1),
        text,
    )
    text = re.sub(
        r"\b(?:past|last|previous|latest) (\d+) fiscal (years?|quarters?)", r"last \1 \2", text
    )
    text = re.sub(r"\b(?:prior|recent) (\d+) (years?|quarters?)", r"last \1 \2", text)
    # A distinct roadmap clause can be handed to document retrieval independently.
    split = re.split(r"\band\s+(?=[^,]*(?:roadmap|adoption|strategy)\b)", text, maxsplit=1)
    q = plan(text, cutoff, policy=policy, **options)
    scope = scope_of(split[0]) if q.metrics else "unknown"
    issue = q.issue
    if re.search(r"\d{4}-\d\d-\d\d", question):
        issue = "Supply dates as structured parameters"
    if q.metrics and scope != "consolidated":
        issue = f"Consolidated data cannot establish {scope} scope"
    if len(split) > 1 and (
        plan(split[1], cutoff).metrics or plan(split[0], cutoff).issuers != q.issuers
    ):
        issue = "Separate the document and financial questions"
    window = "rolling"
    count = q.count
    if re.search(
        r"\b(?:vs\.?|versus|compared (?:to|with)) (?:the )?(?:same quarter (?:of )?)?(?:previous|prior|last) year\b|\byear earlier\b",
        text,
    ):
        window, count = "prior_year", 2
        if q.count != 1 or "revenue_growth" in q.metrics or q.alignment == "exact":
            issue = "Specify one starting observation for the prior-year comparison"
    elif q.year and q.period == "quarter" and not q.quarter and q.count == 1:
        window, count = "full_year", 4
    if scope == "unknown" and not q.metrics and re.search(r"\b(eps|profit|profits)\b", text):
        issue = "Specify a supported financial measure"
    fields = q.model_dump()
    fields.update(
        question=question, count=count, window=window, scope=scope, issue=issue, capex=capex
    )
    if issue:
        fields["route"] = "clarify"
    return Intent(**fields)


class Source(base.Citation):
    role: Literal["input", "verification"]
    amount: Decimal
    unit: str
    accounting_basis: str | None


class Component(BaseModel):
    metric: str
    role: str
    status: base.Status
    amount: Decimal | None = None
    start: date | None = None
    end: date | None = None
    unit: str = "USD"
    accounting_basis: str | None = None
    basis: str = "MISSING"
    formula: str = ""
    missing: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    reason: str = ""
    available_on: date | None = None
    validation_available_on: date | None = None


class Claim(BaseModel):
    issuer: str
    metric: str
    label: str
    scope: Scope
    basis: str
    status: base.Status
    unit: str
    start: date | None
    end: date | None
    observed: Decimal | None
    value: Decimal | None
    decision: Literal["eligible", "qualified", "withheld"]
    reason: str
    formula: str
    formula_version: str = VERSION
    components: list[Component]


class Report(BaseModel):
    request: Intent
    mode: Mode
    synthetic: bool | None = None
    version: str | None = None
    rows: list[Claim] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    comparable: bool | None = None

    def released(self):
        """Downstream projection. Keep inspection fields and source amounts in the audit report."""
        return [
            {
                **r.model_dump(exclude={"observed", "components"}),
                "accessions": sorted({s.accession for p in r.components for s in p.sources}),
            }
            for r in self.rows
            if r.value is not None and r.decision != "withheld"
        ]


def worst(statuses):
    return next(
        (s for s in (*base.BAD, "DERIVED", "REPORTED", "VERIFIED") if s in statuses), "INCOMPLETE"
    )


def calculate(metric, parts, capex: Capex = "positive_spend"):
    """Return inspection amount, status, formula and blocking reason."""
    spec = REGISTRY[metric]
    a, b = parts[0], parts[-1]
    status = worst([p.status for p in parts])
    if spec.operation in ("flow", "balance"):
        return a.amount, status, a.formula, a.reason
    if status in base.BAD or any(p.amount is None for p in parts):
        return (
            None,
            status if status in base.BAD else "INCOMPLETE",
            "",
            "Flagged or missing component",
        )
    if a.unit != b.unit or a.unit != "USD":
        return None, "UNVERIFIED", "", "Component units differ"
    if spec.operation == "growth":
        if (
            not all((a.start, a.end, b.start, b.end))
            or a.accounting_basis != b.accounting_basis
            or not a.accounting_basis
            or abs(((a.end - a.start) - (b.end - b.start)).days) > 1
        ):
            return None, "UNVERIFIED", "", "Prior-year basis or duration differs"
    elif (a.start, a.end) != (b.start, b.end):
        return None, "UNVERIFIED", "", "Component dates differ"
    if spec.operation == "difference":
        if capex == "signed_outflow" and b.amount <= 0:
            return a.amount + b.amount, status, "Operating cash flow + signed CapEx", ""
        if capex == "positive_spend" and b.amount >= 0:
            return a.amount - b.amount, status, "Operating cash flow − positive CapEx", ""
        return None, "UNVERIFIED", "", "CapEx sign conflicts with convention"
    if b.amount <= 0:
        return None, "UNVERIFIED", "", "Nonpositive revenue denominator"
    if spec.operation == "growth":
        return 100 * (a.amount / b.amount - 1), status, "100 × (current / prior − 1)", ""
    return 100 * a.amount / b.amount, status, f"100 × {a.metric} / revenue", ""


def comparison_issues(rows, *, prior_year=False):
    issues = []
    if any(r.value is None for r in rows):
        issues.append("eligibility")
    if len({r.scope for r in rows}) != 1 or any(r.scope != "consolidated" for r in rows):
        issues.append("scope")
    if len({r.unit for r in rows}) != 1:
        issues.append("unit")
    if not prior_year and len({(r.start, r.end) for r in rows}) != 1:
        issues.append("dates")
    durations = [(r.end - r.start).days for r in rows if r.start and r.end]
    if len(durations) != len(rows):
        issues.append("missing dates")
    elif durations and max(durations) - min(durations) > int(prior_year):
        issues.append("duration")
    if (
        any(not p.accounting_basis for r in rows for p in r.components)
        or len({tuple((p.metric, p.accounting_basis) for p in r.components) for r in rows}) != 1
    ):
        issues.append("accounting basis")
    if not prior_year and len({tuple((p.start, p.end) for p in r.components) for r in rows}) != 1:
        issues.append("component dates")
    return issues


SOURCES = """SELECT ticker,metric,period_start,period_end,filed,unit,amount,accession,source_url,
    tag,accounting_basis,kind FROM mapped_facts WHERE ticker=? AND metric IN (SELECT unnest(?))
    AND period_end<=? AND filed<=? ORDER BY metric,period_end,kind"""
CHECKS = """SELECT metric,fy_start,fy_end,input_accessions,q4_accession,status
    FROM reconciliation WHERE ticker=? AND metric IN (SELECT unnest(?))
    AND validation_available_on<=? AND fy_end<=?"""


def label(slot):
    return f"{slot['fiscal_label']} Q{slot['fiscal_q']}"


def prior(slots, slot):
    return next(
        (
            s
            for s in slots
            if base.fiscal_year(s) == base.fiscal_year(slot) - 1
            and s["fiscal_q"] == slot["fiscal_q"]
        ),
        None,
    )


def choose(q, slots):
    if q.window == "full_year":

        def position(s):
            if q.alignment == "calendar":
                end = s["expected_end"]
                return end.year, (end.month - 1) // 3 + 1
            return base.fiscal_year(s), s["fiscal_q"]

        return [
            next((s for s in slots if position(s) == (q.year, i)), None) for i in range(4, 0, -1)
        ]
    selected = base.select_slots(q, slots)
    if q.window == "prior_year" and selected:
        return [selected[0], prior(slots, selected[0])]
    return selected + [None] * (q.count - len(selected))


class Book:
    """Load an issuer once. Only local snapshots selected by 02C.1 are eligible."""

    def __init__(self, db, ticker, q):
        self.q = q
        self.ticker = ticker
        self.slots, self.facts, self.ratios = base.load(db, ticker, q)
        inputs = sorted({i for m in q.metrics for i in REGISTRY[m].inputs})
        args = [ticker, inputs, q.cutoff, q.cutoff]
        self.raw = base.records(db, SOURCES, args)
        self.checks = base.records(db, CHECKS, args)
        self.quarters = (
            base.records(db, base.QUARTERS, [*args, q.cutoff]) if q.period == "ttm" else []
        )

    def lineage(self, name, row):
        keys = set(row["input_accessions"])
        checks = []
        for check in self.checks:
            if (
                check["metric"] == name
                and check["fy_start"] <= row["period_end"]
                and check["fy_end"] >= row["period_start"]
            ):
                checks.append(check)

        # One accession can contain multiple periods. Match the fiscal interval too.
        def check_keys(check):
            return {*check["input_accessions"], check["q4_accession"]} - {None}

        verification = set().union(*(check_keys(c) for c in checks))
        cited = []
        for r in self.raw:
            if r["metric"] != name or r["accession"] not in keys | verification:
                continue
            if not r["source_url"] or r["amount"] is None:
                continue
            in_check = any(
                c["fy_start"] <= r["period_end"] <= c["fy_end"] and r["accession"] in check_keys(c)
                for c in checks
            )
            direct = (
                r["accession"] in keys
                and r["period_end"] == row["period_end"]
                and r["kind"] == ("instant" if name == "inventory" else self.q.period)
            )
            if self.q.period == "ttm":
                direct = (
                    r["accession"] in keys
                    and r["kind"] == "quarter"
                    and row["period_start"] <= r["period_end"] <= row["period_end"]
                )
            derived = row.get("basis") == "derived" or row.get("derived_quarters", 0) > 0
            if not direct and not in_check:
                continue
            is_input = direct or (derived and in_check and r["accession"] in keys)
            cited.append(Source(**r, role="input" if is_input else "verification"))
        return cited, (keys | verification) - {None} - {r.accession for r in cited}

    def component(self, name, s, role):
        q = self.q
        p = Component(metric=name, role=role, status="INCOMPLETE")
        if not s:
            p.reason = "No matching fiscal slot"
            return p
        statuses = []
        if q.period == "ttm":
            index = self.slots.index(s)
            expected = self.slots[index : index + 4]
            for quarter in reversed(expected):
                members = base.match(self.quarters, name, quarter)
                if not members:
                    p.missing.append(label(quarter))
                elif len(members) > 1:
                    statuses.append("UNVERIFIED")
                else:
                    statuses.append(members[0]["status"])
            if len(expected) < 4:
                p.missing.append("Insufficient calendar history")
            if p.missing:
                statuses.append("INCOMPLETE")
        rows = base.match(self.facts, name, s)
        if len(rows) != 1:
            statuses.append("INCOMPLETE" if not rows else "UNVERIFIED")
            p.status = worst(statuses)
            p.reason = "Ambiguous records" if rows else "No eligible observation"
            if p.missing:
                p.reason = "Missing " + ", ".join(p.missing)
            return p
        row = rows[0]
        obs = base.observe(q, self.ticker, name, 0, s, self.slots, self.facts, self.ratios)
        p.sources, missing = self.lineage(name, row)
        p.accounting_basis = row["accounting_basis"]
        p.start, p.end = row["period_start"], row["period_end"]
        p.unit = row["unit"]
        p.available_on = obs.available_on
        p.validation_available_on = obs.validation_available_on
        p.amount = row["amount"]
        p.basis = (
            "CALCULATED"
            if q.period == "ttm"
            else "DERIVED"
            if row.get("basis") == "derived"
            else "REPORTED"
        )
        p.formula = obs.formula or p.basis
        p.status = worst([*statuses, obs.status, row["status"]])
        if obs.status == "UNVERIFIED":
            p.reason = obs.reason
        if missing or not any(c.role == "input" for c in p.sources):
            p.status = worst([p.status, "UNVERIFIED"])
            p.reason = "Unresolved source records"
        return p

    def claim(self, metric, slot, index):
        q = self.q
        spec = REGISTRY[metric]
        parts = [
            self.component(
                name,
                slot,
                "current" if i == 0 else "denominator" if spec.operation == "ratio" else "capex",
            )
            for i, name in enumerate(spec.inputs)
        ]
        if spec.operation == "growth":
            parts.append(
                self.component("revenue", prior(self.slots, slot) if slot else None, "prior")
            )
        a = parts[0]
        amount, status, formula, reason = calculate(metric, parts, q.capex)
        if q.period == "quarter" and metric in ("gross_margin", "rd_intensity") and slot:
            matches = base.match(self.ratios, spec.inputs[0], slot)
            if matches:
                status = worst([status, *[m["status"] for m in matches]])
                if len(matches) != 1 or matches[0]["percent"] is None:
                    amount = None
                    if len(matches) != 1 or status not in base.BAD:
                        status = worst([status, "UNVERIFIED"])
                    reason = "01B withheld the ratio"
            elif amount is not None:
                amount, status, reason = None, "UNVERIFIED", "Missing 01B ratio validation"
        basis = a.basis if spec.operation in ("flow", "balance") else "CALCULATED"
        decision = "withheld"
        if amount is not None and not reason and q.policy != "diagnostic":
            if status == "VERIFIED":
                decision = "eligible"
            elif q.policy == "standard" and (
                status in ("REPORTED", "DERIVED")
                or status == "INCOMPLETE"
                and basis == "REPORTED"
                and q.period == "annual"
            ):
                decision = "qualified"
        if decision == "withheld":
            reason = reason or (
                "Inspection only" if q.policy == "diagnostic" else f"{q.policy} excludes {status}"
            )
        elif decision == "qualified":
            reason = f"{basis} observation, {status} input check"
        period = (
            slot["fiscal_label"]
            if slot and q.period == "annual"
            else label(slot)
            if slot
            else "Unavailable"
        )
        if not slot and q.window == "full_year":
            period = f"FY{q.year} Q{4 - index}"
        return Claim(
            issuer=self.ticker,
            metric=metric,
            label=period,
            scope=q.scope,
            basis=basis,
            status=status,
            unit=spec.unit,
            start=a.start,
            end=a.end,
            observed=amount,
            value=amount if decision != "withheld" else None,
            decision=decision,
            reason=reason,
            formula=formula,
            components=parts,
        )


def retrieve(root: Path, q: Intent, mode: Mode = "DEMO", version: str | None = None):
    report = Report(request=q, mode=mode)
    if q.scope != "consolidated" or q.route not in ("financial", "mixed"):
        report.gaps.append(q.issue or "No consolidated financial request")
        return report
    if mode == "DIAGNOSTIC" and q.policy != "diagnostic":
        raise ValueError("Diagnostic policy required")
    archive = base.snapshot(root, mode, q.cutoff, version)
    if not archive:
        report.gaps.append("No matching snapshot")
        return report
    path, report.synthetic = archive
    report.version = path.stem
    if q.route == "mixed":
        report.gaps.append("Document evidence pending 02C.2")
    with duckdb.connect(str(path), read_only=True) as db:
        for ticker in q.issuers:
            book = Book(db, ticker, q)
            for i, s in enumerate(choose(q, book.slots)):
                for metric in q.metrics:
                    claim = book.claim(metric, s, i)
                    report.rows.append(claim)
                    if claim.decision == "withheld":
                        report.gaps.append(f"{ticker} {metric} {claim.label}: {claim.reason}")
    if len(q.issuers) > 1 or q.window == "prior_year":
        report.comparable = True
    if q.window == "prior_year":
        for ticker in q.issuers:
            for metric in q.metrics:
                group = [
                    row for row in report.rows if row.issuer == ticker and row.metric == metric
                ]
                issues = comparison_issues(group, prior_year=True)
                if issues:
                    report.comparable = False
                    report.gaps.append(
                        f"{ticker} {metric} prior-year comparison blocked by " + ", ".join(issues)
                    )
    if len(q.issuers) > 1:
        stride = q.count * len(q.metrics)
        for i in range(stride):
            group = report.rows[i::stride]
            issues = comparison_issues(group)
            if issues:
                report.comparable = False
                report.gaps.append(
                    f"{group[0].metric} {group[0].label} comparison blocked by " + ", ".join(issues)
                )
    return report
