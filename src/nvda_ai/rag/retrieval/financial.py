"""Read-only retrieval against a single, cutoff-matched 01B archive."""

import calendar
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel

from .intent import REGISTRY, Mode, Request

Status = Literal["VERIFIED", "REPORTED", "DERIVED", "INCOMPLETE", "UNVERIFIED", "CONFLICT"]
BAD = ("CONFLICT", "UNVERIFIED", "INCOMPLETE")


class Observation(BaseModel):
    issuer: str
    metric: str
    slot: int
    label: str
    calendar_source: str
    start: date | None = None
    end: date | None = None
    available_on: date | None = None
    validation_available_on: date | None = None
    unit: str
    value: Decimal | None = None
    diagnostic_value: Decimal | None = None
    status: Status
    formula: str = ""
    accessions: list[str] = []
    reason: str = ""


class Citation(BaseModel):
    ticker: str
    accession: str
    metric: str
    period_start: date | None
    period_end: date
    filed: date
    tag: str
    source_url: str


class Result(BaseModel):
    request: Request
    mode: Mode
    synthetic: bool | None = None
    version: str | None = None
    rows: list[Observation] = []
    gaps: list[str] = []
    comparable: bool | None = None
    sources: list[Citation] = []


def records(db, sql, args=()):
    cur = db.execute(sql, args)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]


def snapshot(root: Path, mode: Mode, cutoff: date, version: str | None = None):
    """Use latest build for this exact cutoff or pin an immutable archive."""
    if mode == "PUBLIC_DOCUMENTS":
        return None
    if mode == "DIAGNOSTIC" and not version:
        raise ValueError("Pin a snapshot version for DIAGNOSTIC")
    bases = {True: root / "cache/notebook01-demo", False: root / "data/processed"}
    candidates = []
    for demo, base in bases.items():
        if mode != "DIAGNOSTIC" and demo != (mode == "DEMO"):
            continue
        for path in (base / "engineering").glob("*.duckdb"):
            if version and version != path.stem:
                continue
            with duckdb.connect(str(path), read_only=True) as db:
                info = db.execute(
                    "SELECT version,cutoff,synthetic,built_at FROM ingestion_history"
                ).fetchall()
                if len(info) != 1 or info[0][:3] != (path.stem, cutoff, demo):
                    continue
                if db.execute("SELECT cutoff,synthetic FROM snapshot").fetchall() != [
                    (cutoff, demo)
                ]:
                    continue
                candidates.append((info[0][3], path, demo))
    return max(candidates)[1:] if candidates else None


# Parameters are values only. No user-supplied identifiers or SQL expressions.
SLOTS = """SELECT * FROM fiscal_periods WHERE ticker=? AND expected_end<=?
    AND (? <> 'annual' OR fiscal_q=4) ORDER BY expected_end DESC"""
QUARTERS = """SELECT * FROM quarterly_financials WHERE ticker=? AND metric IN (SELECT unnest(?))
    AND period_end<=? AND available_on<=? AND coalesce(validation_available_on,available_on)<=?
    ORDER BY period_end"""
ANNUALS = """SELECT f.metric,f.period_start,f.period_end,f.amount,f.unit,f.filed AS available_on,
    f.accounting_basis,[f.accession] AS input_accessions,
    greatest(f.filed,r.validation_available_on) AS validation_available_on,
    coalesce(r.status,'REPORTED') AS status
    FROM mapped_facts f LEFT JOIN reconciliation r ON f.ticker=r.ticker AND f.metric=r.metric
    AND f.period_end=r.fy_end AND f.period_start=r.fy_start
    WHERE f.ticker=? AND f.kind='annual' AND f.metric IN (SELECT unnest(?))
    AND f.period_end<=? AND f.filed<=? AND greatest(f.filed,r.validation_available_on)<=?"""
ROLLING = """SELECT * FROM trailing_twelve_months WHERE ticker=? AND metric IN (SELECT unnest(?))
    AND period_end<=? AND available_on<=? AND validation_available_on<=?"""
BALANCES = """SELECT metric,period_end AS period_start,period_end,amount,unit,filed AS available_on,
    filed AS validation_available_on,[accession] AS input_accessions,'REPORTED' AS status,
    accounting_basis FROM mapped_facts WHERE ticker=? AND kind='instant' AND metric='inventory'
    AND period_end<=? AND filed<=?"""
RATIOS = """SELECT * FROM ratio_quality WHERE ticker=? AND period_end<=? AND available_on<=?
    AND validation_available_on<=?"""


def load(db, ticker, q):
    cutoff = q.cutoff
    slots = records(db, SLOTS, [ticker, cutoff, q.period])
    inputs = sorted({i for m in q.metrics for i in REGISTRY[m].inputs})
    args = [ticker, inputs, cutoff, cutoff, cutoff]
    quarters = records(db, QUARTERS, args) if q.period != "annual" else []
    if q.period == "annual":
        facts = records(db, ANNUALS, args)
    elif q.period == "ttm":
        facts = records(db, ROLLING, args)
        for f in facts:
            members = [
                r
                for r in quarters
                if r["metric"] == f["metric"]
                and f["period_start"] <= r["period_start"] <= r["period_end"] <= f["period_end"]
            ]
            f["input_accessions"] = [a for r in members for a in r["input_accessions"]]
            f["accounting_basis"] = members[0]["accounting_basis"] if len(members) == 4 else None
            if len(members) != 4:
                f["status"] = "UNVERIFIED"
    else:
        facts = quarters
    if "inventory" in inputs:
        facts.extend(records(db, BALANCES, [ticker, cutoff, cutoff]))
    ratios = (
        records(db, RATIOS, [ticker, cutoff, cutoff, cutoff])
        if q.period == "quarter" and set(q.metrics) & {"rd_intensity", "gross_margin"}
        else []
    )
    return slots, facts, ratios


def fiscal_year(slot):
    """Use the reference label when an issuer names a year by its starting year."""
    match = re.fullmatch(r"(?:FY\s*)?(\d{4})", slot["fiscal_label"], re.IGNORECASE)
    return int(match[1]) if match else slot["fy_end"].year


def select_slots(q, slots):
    for index, s in enumerate(slots):
        end = s["expected_end"]
        calendar = q.alignment == "calendar"
        year = end.year if calendar else fiscal_year(s)
        quarter = (end.month - 1) // 3 + 1 if calendar else s["fiscal_q"]
        if q.year and year != q.year or q.quarter and q.quarter != quarter:
            continue
        if q.year and q.period == "ttm" and not q.quarter and quarter != 4:
            continue
        if q.alignment == "exact" and abs((end - q.end).days) > 14:
            continue
        return slots[index : index + q.count]
    return []


def match(facts, name, slot):
    tolerance = 0 if slot["calendar_source"] == "reference" else 14
    return [
        r
        for r in facts
        if r["metric"] == name and abs((r["period_end"] - slot["expected_end"]).days) <= tolerance
    ]


def observe(q, ticker, metric, i, slot, slots, facts, ratios):
    spec = REGISTRY[metric]
    base = {
        "issuer": ticker,
        "metric": metric,
        "slot": i,
        "unit": spec.unit,
        "status": "INCOMPLETE",
        "label": "Unavailable",
        "calendar_source": "unknown",
    }

    def gap(message, status="INCOMPLETE"):
        return Observation(**{**base, "status": status, "reason": message})

    if slot is None:
        return gap("No matching fiscal period by cutoff")
    label = slot["fiscal_label"]
    if q.period != "annual":
        label += f" Q{slot['fiscal_q']}"
    base.update(label=label, calendar_source=slot["calendar_source"], end=slot["expected_end"])
    components = [(m, slot) for m in spec.inputs]
    if spec.operation == "growth":
        prior = next(
            (
                s
                for s in slots
                if fiscal_year(s) == fiscal_year(slot) - 1 and s["fiscal_q"] == slot["fiscal_q"]
            ),
            None,
        )
        if not prior:
            return gap("Missing prior-year calendar")
        components.append(("revenue", prior))
    parts = []
    for name, s in components:
        rows = match(facts, name, s)
        if len(rows) > 1:
            return gap("Ambiguous matches", "UNVERIFIED")
        if not rows:
            return gap(f"No eligible {q.period} {name} ending near {s['expected_end']}")
        parts.append(rows[0])
    a, b = parts[0], parts[-1]
    start, end = a["period_start"], a["period_end"]
    base.update(
        start=start,
        end=end,
        available_on=max(r["available_on"] for r in parts),
        validation_available_on=max(
            max(r["available_on"], r["validation_available_on"] or r["available_on"]) for r in parts
        ),
        accessions=sorted({key for r in parts for key in r["input_accessions"] if key}),
    )
    if q.alignment == "exact" and (start, end) != (q.start, q.end):
        return gap("Actual interval differs from exact request", "UNVERIFIED")
    if q.alignment == "calendar":
        month = 12 if q.period == "annual" else ((slot["expected_end"].month - 1) // 3 + 1) * 3
        target = date(
            slot["expected_end"].year,
            month,
            calendar.monthrange(slot["expected_end"].year, month)[1],
        )
        first = (
            date(target.year, month - 2, 1)
            if q.period == "quarter"
            else date(target.year - int(month < 12), month % 12 + 1, 1)
        )
        if target != end or (spec.operation != "balance" and start != first):
            return gap("Fiscal dates do not span the calendar period", "UNVERIFIED")
    if any(
        r["unit"] != "USD" or not r["accounting_basis"] or not r["input_accessions"] for r in parts
    ):
        return gap("Invalid unit, basis or lineage", "UNVERIFIED")
    if spec.operation == "growth":
        if (
            a["accounting_basis"] != b["accounting_basis"]
            or abs(((end - start) - (b["period_end"] - b["period_start"])).days) > 1
        ):
            return gap("Prior-year basis or duration differs", "UNVERIFIED")
    elif (start, end) != (b["period_start"], b["period_end"]):
        return gap("Component dates differ", "UNVERIFIED")
    status = next(
        (
            s
            for s in (*BAD, "DERIVED", "REPORTED", "VERIFIED")
            if any(r["status"] == s for r in parts)
        ),
        "UNVERIFIED",
    )
    value = a["amount"]
    formula = (
        "Four contiguous quarters"
        if q.period == "ttm"
        else "FY minus Q1, Q2 and Q3"
        if a.get("basis") == "derived"
        else "Reported"
    )
    if spec.operation in ("ratio", "difference", "growth"):
        if status in BAD or value is None or b["amount"] is None:
            return gap(
                "Unavailable or flagged calculation inputs",
                status if status in BAD else "INCOMPLETE",
            )
        if spec.operation == "difference":
            formula = "Operating cash flow minus CapEx"
            value -= b["amount"]
        else:
            if b["amount"] == 0:
                return gap("Zero denominator", "UNVERIFIED")
            if spec.operation == "growth":
                formula = "100 × (revenue / prior-year revenue − 1)"
                value = 100 * (value / b["amount"] - 1)
            else:
                formula = f"100 × {spec.inputs[0]} / revenue"
                value = 100 * value / b["amount"]
                if q.period == "quarter" and metric in ("gross_margin", "rd_intensity"):
                    matched = [
                        r
                        for r in ratios
                        if r["metric"] == spec.inputs[0]
                        and (r["period_start"], r["period_end"]) == (start, end)
                    ]
                    if len(matched) != 1 or matched[0]["percent"] is None:
                        return gap("Ratio withheld by 01B", "UNVERIFIED")
                    value = Decimal(str(matched[0]["percent"]))
                    status = matched[0]["status"]
    if value is None:
        return gap("No eligible value", status if status in BAD else "INCOMPLETE")
    allowed = status not in BAD and (q.policy != "strict" or status == "VERIFIED")
    diagnostic = q.policy == "diagnostic"
    return Observation(
        **{**base, "status": status},
        formula=formula,
        value=value if allowed and not diagnostic else None,
        diagnostic_value=value if diagnostic else None,
        reason="Inspection only"
        if diagnostic
        else ""
        if allowed
        else f"{q.policy} excludes {status}",
    )


def retrieve(root: Path, q: Request, mode: Mode = "DEMO", version: str | None = None) -> Result:
    result = Result(request=q, mode=mode)
    if q.route not in ("financial", "mixed"):
        result.gaps.append(q.issue or "Document retrieval deferred to 02C.2")
        return result
    if mode == "DIAGNOSTIC" and q.policy != "diagnostic":
        raise ValueError("Use diagnostic policy with diagnostic mode")
    source = snapshot(root, mode, q.cutoff, version)
    if not source:
        result.gaps.append("No eligible financial snapshot for this mode and cutoff")
        return result
    path, result.synthetic = source
    result.version = path.stem
    if q.route == "mixed":
        result.gaps.append("Document evidence pending 02C.2")
    with duckdb.connect(str(path), read_only=True) as db:
        for ticker in q.issuers:
            slots, facts, ratios = load(db, ticker, q)
            selected = select_slots(q, slots)
            for metric in q.metrics:
                for i in range(q.count):
                    s = selected[i] if i < len(selected) else None
                    row = observe(q, ticker, metric, i, s, slots, facts, ratios)
                    result.rows.append(row)
                    if row.reason:
                        result.gaps.append(f"{ticker} {metric} {row.label}: {row.reason}")
        keys = sorted({k for r in result.rows for k in r.accessions})
        if keys:
            result.sources = [
                Citation(**r)
                for r in records(
                    db,
                    """SELECT DISTINCT ticker,accession,metric,period_start,period_end,filed,tag,source_url
                FROM latest_facts WHERE ticker IN (SELECT unnest(?))
                AND accession IN (SELECT unnest(?)) AND metric IN (SELECT unnest(?))
                AND filed<=? AND period_end<=? ORDER BY ticker,metric,period_end""",
                    [
                        list(q.issuers),
                        keys,
                        sorted({i for m in q.metrics for i in REGISTRY[m].inputs}),
                        q.cutoff,
                        q.cutoff,
                    ],
                )
            ]
            cited = {(s.ticker, s.accession) for s in result.sources if s.source_url}
            if any((r.issuer, k) not in cited for r in result.rows for k in r.accessions):
                raise ValueError("Unresolved financial provenance")
    if len(q.issuers) > 1:
        result.comparable = all(r.value is not None for r in result.rows) and all(
            len({(r.start, r.end, r.unit) for r in result.rows if r.slot == i and r.metric == m})
            == 1
            for m in q.metrics
            for i in range(q.count)
        )
        if not result.comparable:
            result.gaps.append(
                "Comparison withheld due to missing values or unmatched dates or units"
            )
    return result
