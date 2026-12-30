"""Explicit corroboration search. Sample attestations never enter a public corpus."""

import json
from datetime import date
from decimal import Decimal

from .reconciliation import Cell, classify
from .replay import identity


def corroborate(root, mode, cutoff, branches):
    if mode != "DEMO":
        return [], False
    registry = json.loads((root / "config/evidence_origins.json").read_text(encoding="utf8"))
    origins = {o["id"]: o for o in registry["origins"] if o["mode"] == mode and o["reviewed"]}
    path = "data/samples/engineering/corroboration.json"
    records = json.loads((root / path).read_text(encoding="utf8"))
    sources = {}
    for _, trace in branches:
        if "financial" not in trace:
            continue
        for c in trace["financial"].report.rows:
            for part in c.components:
                for s in part.sources:
                    if s.role == "input" and c.value is not None:
                        sources[identity(s)] = (s, c.scope)
    results = []
    matched = set()
    for row in records:
        o = origins.get(row["origin"])
        if (
            not o
            or date.fromisoformat(row["published"]) > cutoff
            or date.fromisoformat(row["end"]) > cutoff
        ):
            continue
        independent = o["relationship"] == "independent" and o["family"] != "issuer-filings"
        cell = Cell(
            row["issuer"],
            row["tag"],
            date.fromisoformat(row["start"]),
            date.fromisoformat(row["end"]),
            row["scope"],
            row["unit"],
            Decimal(str(row["amount"])),
            row["id"],
            path,
            independent,
        )
        for k, (s, scope) in sources.items():
            check = classify(s, scope, cell)
            if check in {"incomparable", "insufficient"}:
                continue
            results.append(
                {
                    "source": k,
                    "check": check,
                    "origin": o["id"],
                    "family": o["family"],
                    "published": row["published"],
                    "url": path,
                    "record": row["id"],
                }
            )
            if check == "independent corroboration":
                matched.add(k)
    return results, bool(sources) and matched == sources.keys()
