"""02C.3 deterministic reference scoring. Labels never enter the retrieval function."""

import json
from datetime import date
from decimal import Decimal
from math import log2

from .integrated import LocalDocuments
from .validation import validate


def ranking_metrics(grades, ranking):
    values = [grades.get(k, 0) for k in ranking[:5]]

    def dcg(scores):
        return sum((2**v - 1) / log2(i + 2) for i, v in enumerate(scores))

    return next((1 / i for i, v in enumerate(values, 1) if v == 3), 0), dcg(values) / dcg(
        sorted(grades.values(), reverse=True)[:5]
    )


def markers_found(groups, texts):
    return sum(
        any(all(marker.casefold() in text.casefold() for marker in group) for text in texts)
        for group in groups
    )


def score(case, r, t):
    expected = case["expected"]
    rows = r["rows"]
    quotes = r["quotes"]
    target = case["status"] == "supported"
    accepted = r["support"] == "supported"
    demo = case["mode"] == "DEMO"
    day = date.fromisoformat(case["cutoff"])
    passages = {}
    prefix = []
    late = foreign = False
    docs = {}
    references = []
    for pkg, internal in t["branches"]:
        foreign |= pkg.synthetic != demo
        if pkg.documents:
            foreign |= pkg.documents.corpus != ("demo" if demo else "public")
            for hit in pkg.documents.hits:
                late |= max(hit.published, hit.edition) > day
                docs[hit.id] = hit
                prefix.append(hit.snippet)
            passages.update(internal["passages"])
        if pkg.financial:
            audit = internal["financial"]
            foreign |= audit.report.synthetic != demo
            for claim in audit.report.rows:
                for part in claim.components:
                    for s in part.sources:
                        late |= max(s.filed, s.period_end) > day
                        references.append(s.model_dump(exclude={"amount"}))
            for node in audit.nodes.values():
                if node.source:
                    late |= max(node.source.filed, node.source.period_end) > day

    def projection(data, *keys):
        return sorted(
            tuple(Decimal(str(row[k])) if k == "value" else row[k] for k in keys) for row in data
        )

    fields = ["issuer", "metric", "unit"]
    scope = projection(rows, *fields) == projection(expected, *fields) and all(
        x.get("scope", "consolidated") == "consolidated" for x in rows
    )
    numbers = (
        projection(rows, *fields, "value") == projection(expected, *fields, "value")
        if expected
        else None
    )
    aligned = (
        projection(rows, *fields, "period") == projection(expected, *fields, "period")
        if expected
        else None
    )
    cited = sum(
        bool(x["accessions"])
        and set(x["accessions"]) == {s["accession"] for s in x["citations"]}
        and all(
            s in references and s["ticker"] == x["issuer"] and s["source_url"]
            for s in x["citations"]
        )
        for x in rows
    )
    cited += sum(
        x["passage"] in docs
        and x["url"] == docs[x["passage"]].url
        and x["sha256"] == docs[x["passage"]].source_hash
        and x["text"] == passages[x["passage"]][x["start"] : x["end"]]
        for x in quotes
    )
    total = len(rows) + len(quotes)
    groups = case.get("markers", [])
    mrr, ndcg = ranking_metrics(case["grades"], t["ranking"]) if groups else (None, None)
    found = markers_found(groups, passages.values())
    retained = markers_found(groups, [x["text"] for x in quotes])
    routing = (case["route"], case.get("strategy")) == (r["route"], r["strategy"])
    graph = all(v is not False for v in t["replayed"]) if t["replayed"] else None
    links = case.get("links")
    correct = all(
        [
            routing,
            scope,
            numbers is not False,
            aligned is not False,
            graph is not False,
            not late,
            not foreign,
            case["status"] == r["support"],
            cited == total,
            retained == len(groups),
            not links or links == t["required"] == t["matched"] == len(r["links"]),
            not r["paid_api_usd"],
            accepted or not (total or r["links"]),
        ]
    )
    return {
        "id": case["id"],
        "group": case["group"],
        "status": r["support"],
        "passed": correct,
        "routing": routing,
        "scope": scope,
        "numerical": numbers,
        "period": aligned,
        "replay": graph,
        "mrr5": mrr,
        "ndcg5": ndcg,
        "required": links or 0,
        "matched": t["matched"],
        "markers": len(groups),
        "retrieved": found,
        "prefix": markers_found(groups, prefix),
        "released": retained,
        "citations": cited,
        "claims": total,
        "late": late,
        "contamination": foreign,
        "conflict": r["support"] == "conflict",
        "expected_conflict": case["status"] == "conflict",
        "false_accept": accepted and not target,
        "false_reject": target and not accepted,
        "ms": t["ms"],
        "usd": r["paid_api_usd"],
    }


def benchmark(root):
    cases = json.loads((root / "evaluation/golden_dataset/integrated_02c_3.json").read_text())
    lib = LocalDocuments(root)
    results = []
    releases = {}
    audits = {}
    for case in cases:
        r, t = validate(
            root, case["question"], date.fromisoformat(case["cutoff"]), case["mode"], lib
        )
        results.append(score(case, r, t))
        releases[case["id"]] = r
        audits[case["id"]] = t
    return results, releases, audits
