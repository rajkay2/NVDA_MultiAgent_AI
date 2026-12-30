"""Public release policy and distinct filing input counts for 02C.3B."""

from time import perf_counter

from .commercial_events import matches, parse, stages
from .commercial_search import CommercialSearch
from .provenance import corroborate
from .reconciliation import MATCHES
from .reliability import assess

POLICIES = {"standard", "enhanced", "strict", "diagnostic"}


def block(r, status, reason):
    r.update(
        support=status,
        quality="BLOCKED",
        events=[],
        rows=[],
        links=[],
        quotes=[],
        corroboration=[],
        limitations=[],
    )
    r["decisions"] = {k: "withheld" if v == "supported" else v for k, v in r["decisions"].items()}
    r["gaps"].append(reason)


def apply_events(r, t):
    question = r["question"]
    requested = stages(question)
    if not requested or r["route"] != "documents" or r["support"] in {"clarify", "conflict"}:
        return
    candidates = {}
    for pkg, internal in t["branches"]:
        if not pkg.documents:
            continue
        for hit in pkg.documents.hits:
            if (
                max(hit.published, hit.edition) > r["cutoff"]
                or hit.classification != "announcement"
            ):
                continue
            for e in parse(hit, internal["passages"][hit.id], pkg.synthetic):
                if matches(e, question, requested):
                    key = (e.stage, e.product, e.unit)
                    if key in candidates and candidates[key].value != e.value:
                        block(
                            r,
                            "conflict",
                            "Multiple amounts for the requested relation. Specify the period or source.",
                        )
                        return
                    candidates.setdefault(key, e)
    found = {e.stage for e in candidates.values()}
    # Keep independently supported non-event facets, e.g. model names in a price request.
    replaced = {"volume", "schedule", "gpus", "cpus", "transaction", "discount", "planned volume"}
    decisions = {k: v for k, v in r["decisions"].items() if k not in replaced}
    quotes = [q for q in r["quotes"] if not set(q["facets"]) & replaced]
    for name in sorted(requested):
        decisions[name] = "supported" if name in found else "insufficient"
    if "schedule" in r["facets"]:
        decisions["schedule"] = (
            "supported"
            if any(e.period and e.period.startswith("Q") for e in candidates.values())
            else "insufficient"
        )
    for e in candidates.values():
        r["events"].append(e.model_dump())
        key = (e.source, e.start, e.end)
        if not any((q["passage"], q["start"], q["end"]) == key for q in quotes):
            quotes.append(
                {
                    "passage": e.source,
                    "facets": [e.stage],
                    **e.model_dump(
                        include={
                            "publisher",
                            "url",
                            "sha256",
                            "published",
                            "edition",
                            "start",
                            "end",
                            "text",
                        }
                    ),
                }
            )
    r.update(quotes=quotes, decisions=decisions, facets=list(decisions), gaps=[])
    missing = [name for name, v in decisions.items() if v != "supported"]
    if missing:
        r["gaps"].append("Unresolved evidence: " + ", ".join(missing))
    if not quotes:
        block(r, "insufficient", "No attributable event or supported complementary fact")
    else:
        r.update(
            support="partial" if missing else "supported",
            quality="PARTIAL" if missing else "QUALIFIED",
            limitations=[
                "Synthetic commercial exercise."
                if r["mode"] == "DEMO"
                else "Company statement. Preserve the stated stage, unit and timing."
            ],
        )
    t["released"] = sorted(k for k, v in decisions.items() if v == "supported")


def verify_sources(root, r, t, policy):
    if not r["rows"] or policy == "standard":
        return
    records, ok = corroborate(root, r["mode"], r["cutoff"], t["branches"])
    t["provenance"] = records
    if any(x["check"] == "conflict" for x in records):
        r["decisions"]["independence"] = "conflict"
        block(r, "conflict", "Supplemental observation contradicts a comparable financial input")
    elif ok:
        r["decisions"]["independence"] = "supported"
        r["corroboration"] = [x for x in records if x["check"] == "independent corroboration"]
    elif policy == "strict":
        r["decisions"]["independence"] = "insufficient"
        block(r, "insufficient", "Independent support required for every financial input")
    else:
        r["limitations"].append("Independent support unavailable for one or more inputs.")


def counts(r, t):
    inputs = {x["source"] for x in t["links"]}
    retrieved = {x["source"] for x in t["links"] if x.get("passage")}
    matched = {x["source"] for x in t["links"] if x["check"] in MATCHES}
    released = {x["source"] for x in r["links"]}
    if not released <= matched <= retrieved <= inputs:
        raise ValueError("Invalid reconciliation lineage")
    return {
        "required": len(inputs),
        "retrieved_inputs": len(retrieved),
        "matched": len(matched),
        "released_links": len(r["links"]),
        "released_inputs": len(released),
        "withheld_inputs": len(inputs - released),
        "conflict_withheld": len(inputs - released) if r["support"] == "conflict" else 0,
    }


def research(
    root,
    question,
    cutoff,
    mode="DEMO",
    library=None,
    *,
    policy="enhanced",
    event_resolver=apply_events,
):
    if policy not in POLICIES:
        raise ValueError("Unknown verification policy")
    start = perf_counter()
    r, t = assess(root, question, cutoff, mode, library or CommercialSearch(root))
    r.update(policy=policy, events=[])
    event_resolver(r, t)
    verify_sources(root, r, t, policy)
    if policy == "diagnostic":
        t["diagnostic"] = r.copy()
        r = {**r, "gaps": list(r["gaps"])}
        block(r, "insufficient", "Diagnostic evidence stays in the private trace")
    t["filing_counts"] = counts(r, t)
    t["ms"] = round((perf_counter() - start) * 1000, 1)
    return r, t
