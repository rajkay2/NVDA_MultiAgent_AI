"""Gate the downstream release independently of candidate retrieval."""

from time import perf_counter

from .facets import extract, plan_question
from .integrated import run
from .reconciliation import MATCHES, reconcile
from .replay import replay


def validate(root, question, cutoff, mode="DEMO", library=None):
    if mode not in {"DEMO", "LOCAL_RESEARCH", "PUBLIC_DOCUMENTS"}:
        raise ValueError("Diagnostic evidence cannot be released")
    start = perf_counter()
    req = plan_question(question, cutoff, mode)
    plan = req.plans[0]
    release = {
        "question": question,
        "mode": mode,
        "cutoff": cutoff,
        "route": req.route,
        "strategy": plan.strategy if plan.documents else None,
        "publication_year": plan.publication_year,
        "forecast_horizon": req.horizon,
        "facets": req.facets,
        "rows": [],
        "quotes": [],
        "links": [],
        "gaps": [],
        "paid_api_usd": 0,
    }
    trace = {
        "branches": [],
        "ranking": [],
        "full": [],
        "released": [],
        "replayed": [],
        "required": 0,
        "matched": 0,
    }
    conflict = False
    rows = []
    windows = []
    quotes = []
    links = []
    for p in req.plans:
        pkg, internal = run(root, p, library)
        trace["branches"].append((pkg, internal))
        if p.issue:
            release["gaps"].append(p.issue)
            continue
        if pkg.financial:
            a = internal["financial"]
            conflict |= any(c.status == "CONFLICT" for c in a.report.rows)
            release["gaps"].extend(pkg.financial.gaps + pkg.financial.future)
            if not pkg.financial.rows or pkg.financial.comparison in {
                "REVIEW_REQUIRED",
                "NOT_COMPARABLE",
            }:
                release["gaps"].append("Missing or incomparable financial evidence")
            try:
                trace["replayed"].append(replay(a, pkg.financial.rows))
            except (ValueError, KeyError) as exc:
                trace["replayed"].append(False)
                release["gaps"].append(f"Replay rejected: {exc}")
            if p.change or len(req.plans) > 1:
                windows.append(
                    [
                        (
                            c.start,
                            c.end,
                            c.scope,
                            c.metric,
                            c.unit,
                            tuple(x.accounting_basis for x in c.components),
                        )
                        for c in a.report.rows
                    ]
                )
            for r in pkg.financial.rows:
                claim = r["claim_id"]
                if claim == "change":
                    inputs = [a.report.rows[i] for i in range(2)]
                    r = {
                        **r,
                        "accessions": sorted(
                            {
                                s.accession
                                for c in inputs
                                for part in c.components
                                for s in part.sources
                            }
                        ),
                        "period": " vs ".join(f"{c.start}/{c.end}" for c in inputs),
                    }
                elif p.change in {"percent", "absolute"}:
                    continue
                else:
                    inputs = [a.report.rows[int(claim.split("/")[-1])]]
                    r = {**r, "period": f"{r['start']}/{r['end']}"}
                r["citations"] = [
                    s.model_dump(exclude={"amount"})
                    for c in inputs
                    for part in c.components
                    for s in part.sources
                ]
                rows.append(
                    {**r, "branch": len(trace["branches"]) - 1, "snapshot": pkg.financial.version}
                )
        elif p.financial:
            release["gaps"].extend(pkg.gaps or ["Missing financial branch"])
        if p.documents:
            if not pkg.documents or not pkg.documents.hits:
                release["gaps"].append("No eligible document candidates")
                continue
            hits = pkg.documents.hits
            texts = internal["passages"]
            trace["ranking"].extend(h.publisher + str(h.ordinal) for h in hits)
            if "filing" in req.facets and pkg.financial:
                items, total = reconcile(root, pkg, a, texts)
                links.extend(items)
                matched = len({x["source"] for x in items if x["check"] in MATCHES})
                trace["required"] += total
                trace["matched"] += matched
                conflict |= any(x["check"] == "conflict" for x in items)
                if not total or matched != total:
                    release["gaps"].append("Filing support incomplete")
            else:
                full, released, spans = extract(req, hits, texts)
                trace["full"].extend(sorted(full))
                trace["released"].extend(sorted(released))
                quotes.extend(spans)
                if not req.facets or set(req.facets) != released or full != released:
                    release["gaps"].append("Incomplete document evidence")
    if windows and any(w != windows[0] for w in windows):
        release["gaps"].append("Different time windows or accounting bases")
    trace["links"] = links
    release["retrieval"] = [p.status for p, _ in trace["branches"]]
    if conflict:
        release["gaps"].append("Conflicting evidence")
    release["support"] = (
        "conflict"
        if conflict
        else "clarify"
        if any(p.issue for p in req.plans)
        else "insufficient"
        if release["gaps"] or not (rows or quotes)
        else "supported"
    )
    if release["support"] == "supported":
        release.update(rows=rows, quotes=quotes, links=[x for x in links if x["check"] in MATCHES])
    trace["ms"] = round((perf_counter() - start) * 1000, 1)
    return release, trace
