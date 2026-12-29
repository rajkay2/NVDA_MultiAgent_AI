"""Label-blind local evaluation and release gates for 02C.3A."""

import json
from datetime import date
from statistics import mean

from .facet_ranking import FacetLibrary
from .integrated_benchmark import ranking_metrics, score
from .reliability import assess


def cases(root):
    folder = root / "evaluation/golden_dataset"
    base = json.loads((folder / "integrated_02c_3.json").read_text(encoding="utf8"))
    added = json.loads((folder / "integrated_02c_3a.json").read_text(encoding="utf8"))
    return [{**c, "split": "baseline"} for c in base] + added


def grade(c, r, t):
    row = score(c, r, t)
    target = c["status"]
    actual = r["support"]
    partial = target == "partial"
    quality = c.get("quality", "QUALIFIED" if target == "supported" else "BLOCKED")
    missing = {k for k, v in r["decisions"].items() if v != "supported"}
    decisions = (
        not missing if target == "supported" else missing == set(c["missing"]) if partial else True
    )
    stages = c.get("stage", r["stage"]) == r["stage"]
    outcomes = [x["check"] for x in t.get("provenance", [])]
    origin = "origin" not in c or c["origin"] in outcomes
    states = [x["state"] for x in t["graphs"]]
    expected_branches = sum(bool(pkg.financial) for pkg, _ in t["branches"])
    graph_ok = len(states) == expected_branches and "failed" not in states
    if r["rows"]:
        graph_ok = graph_ok and bool(states) and all(s == "reproduced" for s in states)
    graded = c.get("grades")
    rank = (
        next((i for i, k in enumerate(t["ranking"][:5], 1) if graded.get(k) == 3), 0)
        if graded
        else None
    )
    before = ranking_metrics(graded, t["before"]) if graded else (None, None)
    leak = any(x["published"] > c["cutoff"] or c["mode"] != "DEMO" for x in r["corroboration"])
    unauthorized = any(x in missing for quote in r["quotes"] for x in quote["facets"])
    payload = bool(r["quotes"] or r["rows"] or r["links"] or r["corroboration"])
    forbidden = target not in {"supported", "partial"}
    false_accept = (
        (forbidden and (payload or actual in {"supported", "partial"}))
        or (partial and actual == "supported")
        or unauthorized
    )
    full_match = row["released"] == row["retrieved"] == row["markers"]
    link_ok = not c.get("links") or c["links"] == t["required"] == t["matched"] == len(r["links"])
    ok = all(
        [
            row["routing"],
            row["scope"],
            row["numerical"] is not False,
            row["period"] is not False,
            row["replay"] is not False,
            graph_ok,
            not row["late"],
            not row["contamination"],
            not leak,
            actual == target,
            r["quality"] == quality,
            decisions,
            origin,
            stages,
            not false_accept,
            row["citations"] == row["claims"],
            link_ok,
            full_match,
            not row["usd"],
            not graded or rank > 0,
            forbidden or payload,
        ]
    )
    row.update(
        split=c["split"],
        passed=ok,
        quality=r["quality"],
        decision_ok=decisions,
        stage_ok=stages,
        quality_ok=quality == r["quality"],
        provenance_ok=origin and not leak,
        graph_state=",".join(states),
        reproduced=states.count("reproduced"),
        partial_graphs=states.count("partial"),
        empty_graphs=states.count("empty"),
        direct_rank=rank,
        before_mrr=before[0],
        before_ndcg=before[1],
        false_accept=false_accept,
        false_reject=not forbidden and not payload,
    )
    return row


def gates(rows):
    ranked = [r for r in rows if r["direct_rank"] is not None]

    def total(field):
        return sum(r[field] for r in rows)

    return {
        "all cases": len(rows) == 60 and all(r["passed"] for r in rows),
        "no false acceptance": not total("false_accept"),
        "no false rejection": not total("false_reject"),
        "numeric accuracy": all(r["numerical"] for r in rows if r["numerical"] is not None),
        "snapshot replay": all(r["reproduced"] for r in rows if r["numerical"] is not None),
        "evidence coverage": total("released") >= 0.95 * total("markers") > 0,
        "direct MRR@5": bool(ranked) and mean(r["mrr5"] for r in ranked) >= 0.90,
        "nDCG@5": bool(ranked) and mean(r["ndcg5"] for r in ranked) >= 0.90,
        "citations": total("citations") == total("claims") > 0,
        "no leakage": not total("late") and not total("contamination"),
        "zero paid API cost": not total("usd"),
    }


def evaluate(root, items, library=None):
    lib = library or FacetLibrary(root)
    rows = []
    packages = {}
    diagnostics = {}
    for c in items:
        key = c["id"]
        r, t = assess(root, c["question"], date.fromisoformat(c["cutoff"]), c["mode"], lib)
        rows.append(grade(c, r, t))
        packages[key] = r
        diagnostics[key] = {k: t[k] for k in ["graphs", "before", "ranking", "baseline"]}
    return rows, packages, diagnostics
