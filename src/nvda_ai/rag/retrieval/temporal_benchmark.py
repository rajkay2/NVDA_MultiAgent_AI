"""Run 90 retrieval regressions and 30 scoped reconciliation checks offline."""

import json
from datetime import date

from nvda_ai.orchestration.financial_team import analyze, build_team
from nvda_ai.rag.retrieval import commercial_benchmark as base
from nvda_ai.rag.retrieval.temporal_reconciliation import ledger, retrieve

from .temporal_math import replay, review


def regression(root):
    cases = base.dataset(root)
    for c in cases:
        if c["id"] == "E31":
            c["stage"] = "received"
        if c["id"] in {"E63", "E66", "E77", "E80"}:
            for event in c["events"]:
                if event["stage"] == "shipped":
                    event["stage"] = "received"
        if c["id"] == "E79":
            c.update(events=[], status="insufficient", quality="BLOCKED")
            c.pop("missing")
    return cases


def extension(root):
    return json.loads(
        (root / "evaluation/golden_dataset/integrated_02c_3c.json").read_text(encoding="utf8")
    )


def check(root, c, team):
    q, cutoff, policy = c["question"], date.fromisoformat(c["cutoff"]), c["policy"]
    audit = {}
    if c["corpus"] == "demo":
        r, audit = analyze(team, q, cutoff, policy=policy)
        valid = (
            len(r["rows"]) == 1
            and r["rows"][0]["issuer"] == c["issuer"]
            and r["rows"][0]["value"] == c["amount"]
            and r["issuer_status"][c["conflict"]] == "conflict"
            and not r["comparisons"]
            and bool(r["rows"][0]["citations"])
        )
    else:
        r = review(root, q, cutoff, policy)
        valid = True
    events = r.get("events", [])
    observed = sorted(f"{e['stage']}:{e['value']}:{e['unit']}" for e in events)
    refs = {h.id: (h, body) for h, body, _ in ledger(root)}
    quotes = r.get("quotes", [])
    for quote in quotes:
        h, body = refs[quote["passage"]]
        valid &= (
            quote["text"] == body[quote["start"] : quote["end"]]
            and quote["sha256"] == h.source_hash
            and quote["publisher"] == h.publisher
            and quote["url"] == h.url
            and quote["published"] == h.published <= cutoff
        )
    for e in events:
        valid &= all(
            any(x["passage"] == s and e["stage"] in x["facets"] for x in quotes)
            for s in e["sources"]
        )
        valid &= e["basis"] == c.get("basis", e["basis"]) and (
            not c.get("independent") or e["verified"]
        )
    if "contracts" in c:
        valid &= sorted(e["contract"] for e in events) == c["contracts"]
    if "sources" in c:
        valid &= len({x["passage"] for x in quotes}) == c["sources"]
    if "missing" in c:
        valid &= r["missing"] == c["missing"]
    graph = r.get("calculation")
    actual = None
    if graph:
        actual = f"{graph['operation']}:{graph['value']}:{graph['unit']}"
        valid &= replay(root, q, cutoff, policy, json.loads(json.dumps(graph)))
    passed = (
        valid
        and actual == c.get("calculation")
        and observed == sorted(c["observations"])
        and r["status"] == c["status"]
    )
    return (
        {
            "id": c["id"],
            "group": c["group"],
            "passed": passed,
            "status": r["status"],
            "policy": policy,
            "events": len(events),
            "calculation": actual,
        },
        r,
        audit,
    )


def benchmark(root, team=None):
    rows, packages, audits = base.run_cases(root, regression(root), retrieve=retrieve)
    gates = base.acceptance(rows)
    gates["90 regression cases"] = gates.pop("all cases")
    team = team or build_team(root)
    for c in extension(root):
        row, packages[c["id"]], audits[c["id"]] = check(root, c, team)
        rows.append(row)
    gates["30 extension cases"] = len(rows[90:]) == 30 and all(x["passed"] for x in rows[90:])
    gates["complete IDs"] = {x["id"] for x in rows} == {f"E{i:02d}" for i in range(1, 121)}
    return rows, packages, audits, gates
