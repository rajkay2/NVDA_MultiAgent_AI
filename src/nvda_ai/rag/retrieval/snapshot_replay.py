"""Private, versioned replay artifacts. No fallback to a newer financial snapshot."""

import itertools
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel

from .financial import snapshot
from .financial_evidence import Audit, finance
from .intent import REGISTRY
from .replay import replay
from .research_plan import ResearchPlan


class Artifact(BaseModel):
    schema_version: Literal["02C.3A-v1"] = "02C.3A-v1"
    plan: ResearchPlan
    audit: Audit


def consecutive(periods):
    if any(x[1] + timedelta(days=1) != y[0] for x, y in itertools.pairwise(periods)):
        raise ValueError("Gap, reversal or overlap in fiscal quarters")


def semantics(db, plan, a):
    """Resolve node intervals separately from the financial retriever."""
    slots = {}
    for ticker, fy, end, q, start, stop in db.execute(
        "SELECT ticker,fy_start,fy_end,fiscal_q,expected_start,expected_end FROM fiscal_periods"
    ).fetchall():
        slots[ticker, start, stop] = (fy, end, q)
    memo = {}

    def period(k):
        if k in memo:
            return memo[k]
        node = a.nodes[k]
        if node.source:
            s = node.source
            info = (s.period_start, s.period_end, s.metric, s.ticker)
            if not db.execute(
                """SELECT 1 FROM mapped_facts WHERE ticker=? AND metric=? AND accession=?
              AND period_start IS NOT DISTINCT FROM ? AND period_end=? AND filed=? AND amount=? AND unit=?
              AND tag=? AND source_url=? AND accounting_basis IS NOT DISTINCT FROM ?""",
                [
                    s.ticker,
                    s.metric,
                    s.accession,
                    s.period_start,
                    s.period_end,
                    s.filed,
                    s.amount,
                    s.unit,
                    s.tag,
                    s.source_url,
                    s.accounting_basis,
                ],
            ).fetchone():
                raise ValueError("Source missing from pinned DuckDB facts")
        else:
            parts = [period(i) for i in node.inputs]
            start, end, metric, ticker = parts[0]
            info = parts[0]
            if len(parts) == 4:
                if any(p[2:] != info[2:] for p in parts):
                    raise ValueError("Mixed fiscal series")
                quarters = parts if node.operation == "sum" else parts[1:]
                consecutive(quarters)
                keys = [slots.get((ticker, p[0], p[1])) for p in quarters]
                if not all(keys):
                    raise ValueError("Unrecognized fiscal interval")
                if node.operation == "sum":
                    info = (start, parts[-1][1], metric, ticker)
                else:
                    fourth = parts[-1][1] + timedelta(days=1)
                    if keys != [(start, end, i) for i in (1, 2, 3)] or slots.get(
                        (ticker, fourth, end)
                    ) != (start, end, 4):
                        raise ValueError("Invalid Q4 residual")
                    info = (fourth, end, metric, ticker)
            elif k == "change":
                if (
                    plan.change not in ("absolute", "percent")
                    or node.operation != ("growth" if plan.change == "percent" else "subtract")
                    or parts[1][2:] != info[2:]
                ):
                    raise ValueError("Wrong change formula")
                if plan.cadence == "QoQ":
                    consecutive(parts[::-1])
                    if not all((ticker, p[0], p[1]) in slots for p in parts):
                        raise ValueError("Invalid quarter pair")
                elif plan.cadence != "YoY" or not (
                    357 <= (end - parts[1][1]).days <= 373
                    and 357 <= (start - parts[1][0]).days <= 373
                ):
                    raise ValueError("Invalid annual comparison")
                elif plan.financial.period == "quarter":
                    periods = [slots.get((ticker, p[0], p[1])) for p in parts]
                    if not all(periods) or periods[0][2] != periods[1][2]:
                        raise ValueError("YoY requires matching fiscal quarters")
            else:
                if not k.startswith("claim/") or k not in a.roots:
                    raise ValueError("Unexpected operation")
                c = a.report.rows[int(k.split("/")[1])]
                spec = REGISTRY[c.metric]
                op = spec.operation
                if op == "difference":
                    op = "signed_sum" if plan.financial.capex == "signed_outflow" else "subtract"
                if node.operation != op or tuple(p[2] for p in parts) != spec.inputs:
                    raise ValueError("Wrong formula or operand order")
                if parts[1][:2] != info[:2]:
                    raise ValueError("Mismatched component periods")
                info = (start, end, c.metric, ticker)
        memo[k] = info
        return info

    for key, k in a.roots.items():
        info = period(k)
        if key != "change":
            c = a.report.rows[int(key.split("/")[-1])]
            if info != (c.start, c.end, c.metric, c.issuer):
                raise ValueError("Root interval or metric mismatch")
            if plan.financial.period == "quarter" and (c.issuer, c.start, c.end) not in slots:
                raise ValueError("Unrecognized quarter")
            if plan.financial.period == "annual" and (c.issuer, c.start, c.end) not in {
                (t, fy, en) for (t, _, _), (fy, en, _) in slots.items()
            }:
                raise ValueError("Unrecognized year")
    for ids in a.partial.values():
        for k in ids:
            period(k)


def restore(root: Path, path: Path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != path.stem:
        raise ValueError("Modified audit artifact")
    record = Artifact.model_validate_json(raw)
    plan, a = record.plan, record.audit
    if not plan.version or plan.version != a.report.version or plan.financial != a.report.request:
        raise ValueError("Unpinned request")
    pinned = snapshot(root, plan.mode, plan.cutoff, plan.version)
    if not pinned or pinned[1] != a.report.synthetic:
        raise ValueError("Pinned snapshot unavailable")
    data, fresh = finance(root, plan)
    n = replay(a, data.rows)
    with duckdb.connect(str(pinned[0]), read_only=True) as db:
        semantics(db, plan, a)
    if fresh != a:
        raise ValueError("Graph differs from snapshot reconstruction")
    state = "reproduced" if a.roots else "partial" if a.partial else "empty"
    return {"state": state, "nodes": n, "version": plan.version, "artifact": path.name}


def persist(root, plan, a):
    if not a.report.version:
        raise ValueError("No snapshot version")
    payload = (
        Artifact(plan=plan.model_copy(update={"version": a.report.version}), audit=a)
        .model_dump_json()
        .encode()
    )
    folder = root / "evaluation/results/02c_3a/private"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (sha256(payload).hexdigest() + ".json")
    if not path.exists():
        path.write_bytes(payload)
    return restore(root, path)
