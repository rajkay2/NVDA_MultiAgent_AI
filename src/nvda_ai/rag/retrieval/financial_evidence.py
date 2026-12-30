"""Audit-only calculation graph and the sanitized financial branch of 02C.2."""

from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, Field

from . import financial as base
from .intent import REGISTRY
from .research_plan import ResearchPlan
from .validated_financial import Book, Report, Source, label, retrieve

Comparison = Literal[
    "COMPARABLE", "QUALIFIED_COMPARISON", "NOT_COMPARABLE", "REVIEW_REQUIRED", "NOT_REQUESTED"
]


class Node(BaseModel):
    operation: Literal["source", "sum", "subtract", "ratio", "growth", "signed_sum"]
    amount: Decimal
    inputs: list[str] = Field(default_factory=list)
    source: Source | None = None


class Audit(BaseModel):
    report: Report
    source_records: dict[str, str] = Field(default_factory=dict)
    nodes: dict[str, Node] = Field(default_factory=dict)
    roots: dict[str, str] = Field(default_factory=dict)
    partial: dict[str, list[str]] = Field(default_factory=dict)
    future: list[str] = Field(default_factory=list)

    def leaf(self, s):
        key = f"{s.ticker}/{s.accession}/{s.metric}/{s.period_start}/{s.period_end}"
        node = Node(operation="source", amount=s.amount, source=s.model_copy(deep=True))
        if key in self.nodes and self.nodes[key] != node:
            raise ValueError("Inconsistent source identity")
        self.source_records[key] = s.model_dump_json()
        self.nodes[key] = node
        return key

    def calculation(self, key, op, inputs, expected=None):
        if not inputs or any(i not in self.nodes for i in inputs):
            raise ValueError("Unresolved dependency")
        values = [self.nodes[i].amount for i in inputs]
        first = values[0]
        if op == "subtract":
            amount = first - sum(values[1:])
        elif op in ("ratio", "growth"):
            if values[1] <= 0:
                raise ValueError("Nonpositive denominator")
            amount = 100 * (first / values[1] - int(op == "growth"))
        else:
            amount = sum(values)
        if expected is not None and amount != expected:
            raise ValueError("Calculation differs from reported result")
        self.nodes[key] = Node(operation=op, amount=amount, inputs=inputs)
        return key

    def observation(self, component):
        sources = [s for s in component.sources if s.role == "input"]
        if component.basis == "DERIVED":
            annual = [s for s in sources if s.period_end == component.end]
            quarters = sorted(
                [s for s in sources if s.period_end != component.end], key=lambda s: s.period_end
            )
            if len(annual) != 1 or len(quarters) != 3:
                raise ValueError("Expected one annual and three quarterly inputs")
            key = f"residual/{annual[0].ticker}/{component.metric}/{component.end}"
            return self.calculation(
                key, "subtract", [self.leaf(s) for s in annual + quarters], component.amount
            )
        matches = [
            s for s in sources if s.period_end == component.end and s.amount == component.amount
        ]
        if len(matches) != 1:
            raise ValueError("Ambiguous direct source")
        return self.leaf(matches[0])


class FinancialResult(BaseModel):
    version: str | None = None
    comparison: Comparison = "NOT_REQUESTED"
    rows: list[dict] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    future: list[str] = Field(default_factory=list)
    partial_sources: dict[str, list[str]] = Field(default_factory=dict)


def compare(rows, compatible, *, adjacent=False) -> Comparison:
    if compatible is False or any(c.value is None for c in rows):
        return "NOT_COMPARABLE"
    if adjacent:
        if len(rows) != 2:
            return "NOT_COMPARABLE"
        a, b = rows
        if (
            not a.start
            or not b.end
            or b.end + timedelta(days=1) != a.start
            or (a.metric, a.unit, a.scope) != (b.metric, b.unit, b.scope)
            or [p.accounting_basis for p in a.components]
            != [p.accounting_basis for p in b.components]
        ):
            return "NOT_COMPARABLE"
        if abs(((a.end - a.start) - (b.end - b.start)).days) > 3:
            return "REVIEW_REQUIRED"
    if any(c.status == "INCOMPLETE" for c in rows):
        return "QUALIFIED_COMPARISON"
    return "COMPARABLE" if all(c.decision == "eligible" for c in rows) else "QUALIFIED_COMPARISON"


def future_slots(db, request, issuer):
    if not request.year:
        return {}
    slots = base.records(
        db,
        "SELECT * FROM fiscal_periods WHERE ticker=? AND expected_end>?",
        [issuer, request.cutoff],
    )
    found = {}
    for s in slots:
        end = s["expected_end"]
        year, quarter = (
            (end.year, (end.month - 1) // 3 + 1)
            if request.alignment == "calendar"
            else (base.fiscal_year(s), s["fiscal_q"])
        )
        if year == request.year:
            found[quarter] = end
    return found


def add_graph(audit, db):
    report = audit.report
    q = report.request
    for ticker in q.issuers:
        future = future_slots(db, q, ticker)
        quarter_book = (
            Book(
                db,
                ticker,
                q.model_copy(
                    update={"period": "quarter", "alignment": "fiscal", "start": None, "end": None}
                ),
            )
            if q.period == "ttm"
            else None
        )
        issuer_rows = [(i, r) for i, r in enumerate(report.rows) if r.issuer == ticker]
        for n, (i, c) in enumerate(issuer_rows):
            key = f"claim/{i}"
            quarter = 4 - n // len(q.metrics) if q.window == "full_year" else q.quarter or 4
            if (
                (q.window == "full_year" or n < len(q.metrics))
                and quarter in future
                and c.start is None
                and (q.period != "quarter" or q.quarter or q.window == "full_year")
            ):
                old = f"{ticker} {c.metric} {c.label}: {c.reason}"
                if old in report.gaps:
                    report.gaps.remove(old)
                c.reason = f"Future period ending {future[quarter]}"
                audit.future.append(f"{ticker} {c.metric} {future[quarter]}")
                continue
            deps = []
            try:
                for j, p in enumerate(c.components):
                    if quarter_book:
                        s = next((k for k in quarter_book.slots if label(k) == c.label), None)
                        if p.end:
                            s = next(
                                (
                                    k
                                    for k in quarter_book.slots
                                    if abs((k["expected_end"] - p.end).days) <= 14
                                ),
                                None,
                            )
                        if not s:
                            continue
                        idx = quarter_book.slots.index(s)
                        members = []
                        for slot in reversed(quarter_book.slots[idx : idx + 4]):
                            part = quarter_book.component(p.metric, slot, "quarter")
                            if part.amount is not None and part.status not in base.BAD:
                                members.append(audit.observation(part))
                        if p.amount is None or p.status in base.BAD:
                            audit.partial[f"{key}/{p.metric}/{j}"] = members
                        elif len(members) == 4:
                            deps.append(
                                audit.calculation(f"{key}/ttm/{j}", "sum", members, p.amount)
                            )
                        else:
                            raise ValueError("Rolling inputs incomplete")
                    elif c.value is not None:
                        deps.append(audit.observation(p))
                if c.value is None:
                    continue
                operation = REGISTRY[c.metric].operation
                if operation in ("flow", "balance"):
                    audit.roots[key] = deps[0]
                else:
                    op = (
                        ("signed_sum" if q.capex == "signed_outflow" else "subtract")
                        if operation == "difference"
                        else operation
                    )
                    audit.roots[key] = audit.calculation(key, op, deps, c.value)
            except (ValueError, IndexError) as exc:
                c.value = None
                c.decision = "withheld"
                c.reason = f"Lineage review required: {exc}"
                report.gaps.append(f"{ticker} {c.metric}: {c.reason}")


def finance(root: Path, plan: ResearchPlan):
    q = plan.financial
    report = retrieve(root, q, mode=plan.mode, version=plan.version)
    audit = Audit(report=report)
    if report.version:
        path, synthetic = base.snapshot(root, plan.mode, q.cutoff, report.version)
        if synthetic != report.synthetic:
            raise ValueError("Financial corpus mismatch")
        with duckdb.connect(str(path), read_only=True) as db:
            add_graph(audit, db)
    result = FinancialResult(version=report.version, gaps=report.gaps, future=audit.future)
    for k, ids in audit.partial.items():
        result.partial_sources[k] = ids
    for key, row in zip(audit.roots, report.released(), strict=True):
        result.rows.append({**row, "claim_id": key, "dependency": audit.roots[key]})
    if plan.change or report.comparable is not None:
        result.comparison = (
            compare(report.rows, report.comparable, adjacent=plan.cadence == "QoQ")
            if report.rows
            else "NOT_COMPARABLE"
        )
    if plan.change and result.comparison in ("REVIEW_REQUIRED", "NOT_COMPARABLE"):
        result.gaps.append("Change blocked by comparison checks")
    elif plan.change in ("absolute", "percent"):
        op = "subtract" if plan.change == "absolute" else "growth"
        try:
            key = audit.calculation("change", op, [audit.roots["claim/0"], audit.roots["claim/1"]])
        except ValueError as exc:
            result.gaps.append(str(exc))
        else:
            audit.roots[key] = key
            result.rows.append(
                {
                    "issuer": q.issuers[0],
                    "claim_id": key,
                    "dependency": key,
                    "metric": q.metrics[0] + "_" + plan.change + "_change",
                    "label": plan.cadence,
                    "value": audit.nodes[key].amount,
                    "unit": "USD" if op == "subtract" else "%",
                    "inputs": ["claim/0", "claim/1"],
                    "decision": "qualified"
                    if result.comparison == "QUALIFIED_COMPARISON"
                    else "eligible",
                }
            )
    return result, audit
