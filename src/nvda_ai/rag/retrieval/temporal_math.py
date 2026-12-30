"""Conservative arithmetic on released inputs. All results support source-bound replay."""

import json
import re
from datetime import date, timedelta
from decimal import Decimal
from itertools import combinations

from .temporal_events import Observation, products
from .temporal_reconciliation import ledger, reconcile


def calculation(op, value, unit, inputs, assumption):
    return {
        "version": 1,
        "operation": op,
        "value": str(value),
        "unit": unit,
        "inputs": inputs,
        "assumption": assumption,
    }


def duration(root, cutoff):
    rows = json.loads(
        (root / "data/samples/commercial/fiscal_weeks.json").read_text(encoding="utf8")
    )
    weekly = []
    end = None
    for row in rows:
        start = date.fromisoformat(row["start"])
        if end and start != end + timedelta(days=1):
            return None
        end = date.fromisoformat(row["end"])
        days = (end - start).days + 1
        if not end <= date.fromisoformat(row["published"]) <= cutoff or days not in {364, 371}:
            return None
        row["weeks"] = days // 7
        weekly.append(Decimal(row["revenue"]) / row["weeks"])
    if len(weekly) != 2 or weekly[0] <= 0:
        return None
    return calculation(
        "weekly_growth",
        (weekly[1] / weekly[0] - 1) * 100,
        "%",
        rows,
        "Compare mean weekly USD revenue in consecutive fiscal years. No seasonal adjustment.",
    )


def compute(op, events):
    obs = [Observation.model_validate(e) for e in events]
    if not obs or len({e.identity() for e in obs}) != len(obs):
        return None
    inputs = [
        {
            "sources": e["sources"],
            "hash": e["sha256"],
            "start": e["start"],
            "stage": e["stage"],
            "unit": e["unit"],
            "value": str(e["value"]),
            "contract": e["contract"],
        }
        for e in events
    ]
    if op in {"sum", "difference"}:
        if len({(e.stage, e.buyer, e.seller, e.unit, e.product) for e in obs}) != 1 or any(
            not e.period for e in obs
        ):
            return None
        if op == "sum":
            if any(e.basis != "incremental" for e in obs):
                return None
            for a, b in combinations(obs, 2):
                if max(a.period.start, b.period.start) <= min(a.period.end, b.period.end) and not (
                    a.contract and b.contract and a.contract != b.contract
                ):
                    return None
            return calculation(
                op,
                sum(e.value for e in obs),
                obs[0].unit,
                inputs,
                "Documented flows only. Distinct contracts represent distinct deliveries.",
            )
        if len(obs) == 2:
            a, b = sorted(obs, key=lambda e: e.period.end)
            if (
                a.basis == b.basis == "cumulative"
                and a.period.start == b.period.start
                and a.period.end < b.period.end
                and b.value >= a.value
                and a.contract == b.contract
            ):
                return calculation(
                    op,
                    b.value - a.value,
                    b.unit,
                    inputs,
                    "Later cumulative amount less earlier amount on the same basis.",
                )
    if len(obs) != 2:
        return None
    by_stage = {e.stage: e for e in obs}
    if op == "multiply" and set(by_stage) == {"configuration", "shipped"}:
        a, b = by_stage["configuration"], by_stage["shipped"]
        if (
            b.unit == "rack"
            and b.product.upper() in products(a.system or "")
            and b.basis == "incremental"
            and a.unit == "GPU"
        ):
            return calculation(
                op,
                a.value * b.value,
                a.unit,
                inputs,
                "All shipped racks use the specified configuration. Component count is implied.",
            )
    if op == "divide" and set(by_stage) == {"received", "transaction"}:
        a, b = by_stage["transaction"], by_stage["received"]
        if (
            a.unit == "USD"
            and b.unit in {"GPU", "CPU", "TPU"}
            and b.value > 0
            and b.basis == "incremental"
            and all(
                getattr(a, k) and getattr(a, k) == getattr(b, k)
                for k in ["contract", "buyer", "seller", "product", "period"]
            )
        ):
            return calculation(
                op,
                a.value / b.value,
                "USD/unit",
                inputs,
                "Entire contract payment assigned to these received units.",
            )
    return None


def review(root, question, cutoff, policy="enhanced"):
    if re.search("duration-adjusted revenue growth", question, re.IGNORECASE):
        graph = duration(root, cutoff) if policy in {"standard", "enhanced"} else None
        return {
            "status": "supported" if graph else "insufficient",
            "events": [],
            "quotes": [],
            "calculation": graph,
        }
    r = reconcile(root, question, cutoff, ledger(root), policy)
    for pattern, op in [
        ("sum", "sum"),
        ("incremental", "difference"),
        ("implied unit price", "divide"),
        ("implied.*rack", "multiply"),
    ]:
        if re.search(pattern, question, re.IGNORECASE) and r["events"]:
            graph = compute(op, r["events"]) if r["status"] == "supported" else None
            if graph:
                r["calculation"] = graph
            else:
                r["missing"].append("calculation")
                r["status"] = "partial"
            break
    return r


def replay(root, question, cutoff, policy, artifact):
    expected = review(root, question, cutoff, policy).get("calculation")
    return bool(expected) and expected == artifact
