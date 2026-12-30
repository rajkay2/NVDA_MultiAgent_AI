"""90 case commercial regression suite. Retrieval never receives expected facts."""

import json
from datetime import date
from decimal import Decimal

from .commercial_search import CommercialSearch, FixtureSearch
from .commercial_validation import research
from .integrated_benchmark import ranking_metrics
from .reliability_benchmark import cases, gates, grade


def dataset(root):
    base = [{**x, "split": "regression", "policy": "standard"} for x in cases(root)]
    new = json.loads(
        (root / "evaluation/golden_dataset/integrated_02c_3b.json").read_text(encoding="utf8")
    )
    return base + new


def event_key(e):
    return (
        e["stage"],
        e["product"],
        Decimal(str(e["value"])),
        e["unit"],
        e["buyer"],
        e["seller"],
        e["source"],
    )


def evaluate_case(c, r, t):
    row = grade(c, r, t)
    counts = t["filing_counts"]
    events = r["events"]
    expected = c.get("events")
    accurate = (
        (
            len(events) == len(expected)
            and {event_key(e) for e in events} == {event_key(e) for e in expected}
        )
        if expected is not None
        else None
    )
    refs = {
        h.id: (h, internal["passages"][h.id])
        for pkg, internal in t["branches"]
        if pkg.documents
        for h in pkg.documents.hits
    }

    def cited(e):
        hit, text = refs[e["source"]]
        return (
            e["text"] == text[e["start"] : e["end"]]
            and e["sha256"] == hit.source_hash
            and e["url"] == hit.url
            and e["publisher"] == hit.publisher
            and max(e["published"], e["edition"]) <= r["cutoff"]
            and e["synthetic"] == (c["mode"] == "DEMO")
            and any(q["passage"] == hit.id and q["text"] == e["text"] for q in r["quotes"])
        )

    event_citations = sum(cited(e) for e in events)
    accounting = (
        counts["required"] == t["required"]
        and counts["matched"] == t["matched"]
        and counts["released_inputs"] + counts["withheld_inputs"] == counts["required"]
        and counts["required"] == c.get("inputs", counts["required"])
        and counts["released_links"] == c.get("links", counts["released_links"])
    )
    row.update(
        **counts,
        policy=r["policy"],
        accounting=accounting,
        events=len(events),
        event_accuracy=accurate,
        event_citations=event_citations,
        event_references=len(expected or []),
        unexpected_events=0,
        missed_events=0,
    )
    if expected is not None:
        actual_set = {event_key(e) for e in events}
        reference = {event_key(e) for e in expected}
        row["unexpected_events"] = len(actual_set - reference)
        row["missed_events"] = len(reference - actual_set)
        row["false_accept"] |= bool(row["unexpected_events"])
        row["false_reject"] |= bool(row["missed_events"])
    if expected:
        grades = {e["source"]: 3 for e in expected}
        order = [h.id for pkg, _ in t["branches"] if pkg.documents for h in pkg.documents.hits]
        row["fixture_mrr"], row["fixture_ndcg"] = ranking_metrics(grades, order)
        row["fixture_before_mrr"], row["fixture_before_ndcg"] = ranking_metrics(grades, t["before"])
    row["passed"] &= accurate is not False and accounting and event_citations == len(events)
    return row


def run_cases(root, items, lib=None, *, retrieve=research):
    lib = lib or CommercialSearch(root)
    rows = []
    packages = {}
    audit = {}
    collections = {}
    for c in items:
        key = c["id"]
        corpus = c.get("corpus")
        search = lib
        if corpus in {"development", "holdout"}:
            if corpus not in collections:
                collections[corpus] = FixtureSearch(root, corpus)
            search = collections[corpus]
        r, t = retrieve(
            root,
            c["question"],
            date.fromisoformat(c["cutoff"]),
            c["mode"],
            search,
            policy=c.get("policy", "enhanced"),
        )
        rows.append(evaluate_case(c, r, t))
        packages[key] = r
        audit[key] = {k: t[k] for k in ["graphs", "before", "ranking", "filing_counts"]}
        if corpus in collections:
            audit[key]["ranking"] = [h.id for pkg, _ in t["branches"] for h in pkg.documents.hits]
    return rows, packages, audit


def acceptance(rows):
    checks = gates(rows)
    checks["all cases"] = len(rows) == len({r["id"] for r in rows}) == 90 and all(
        r["passed"] for r in rows
    )
    checks["filing input accounting"] = all(r["accounting"] for r in rows)
    checks["commercial events"] = sum(r["event_references"] for r in rows) > 0 and all(
        r["event_accuracy"] is not False for r in rows
    )
    checks["event citations"] = all(r["event_citations"] == r["events"] for r in rows)
    checks["verified packages"] = sum(r["quality"] == "VERIFIED" for r in rows) >= 3
    checks["unseen documents"] = sum(r["split"] == "unseen" and r["passed"] for r in rows) == 6
    return checks
