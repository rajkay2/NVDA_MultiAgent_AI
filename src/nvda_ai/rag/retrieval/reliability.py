"""02C.3A release boundary. Only the first return value is for specialists."""

from time import perf_counter

from .claim_support import excerpts, required
from .facet_ranking import FacetLibrary
from .facets import plan_question
from .provenance import corroborate
from .snapshot_replay import persist
from .validation import validate


def assess(root, question, cutoff, mode="DEMO", library=None):
    start = perf_counter()
    req = plan_question(question, cutoff, mode)
    names, stage = required(question, req)
    lib = library or FacetLibrary(root)
    lib.before = []
    result, t = validate(root, question, cutoff, mode, lib)
    original = result["support"]
    t.update(before=lib.before.copy(), graphs=[], baseline=original)
    decisions = {}
    blocked = original in {"clarify", "conflict"}
    result.update(stage=stage, facets=names, corroboration=[], quality="BLOCKED")
    if req.route != "documents":
        for pkg, internal in t["branches"]:
            if "financial" not in internal:
                continue
            try:
                t["graphs"].append(persist(root, pkg.plan, internal["financial"]))
            except (ValueError, KeyError, OSError) as exc:
                blocked = True
                result["gaps"].append(f"Snapshot replay failed: {exc}")
                t["graphs"].append({"state": "failed"})
        decisions["financial"] = "supported" if result["rows"] and not blocked else "withheld"
        if "filing" in names:
            decisions["filing"] = (
                "supported" if result["links"] and t["matched"] == t["required"] else "insufficient"
            )
    if "independence" in names and not blocked:
        records, ok = corroborate(root, mode, cutoff, t["branches"])
        t["provenance"] = records
        conflict = any(r["check"] == "conflict" for r in records)
        if conflict:
            original = "conflict"
            blocked = True
            result["gaps"].append("Reviewed source contradicts a filing input")
        elif ok:
            result["corroboration"] = [
                r for r in records if r["check"] == "independent corroboration"
            ]
        decisions["independence"] = (
            "conflict" if conflict else "supported" if ok else "insufficient"
        )
    # Never promote filing numbers into public article evidence.
    found = set()
    quotes = []
    if not blocked:
        for pkg, internal in t["branches"]:
            if pkg.documents:
                spans, satisfied = excerpts(
                    req, names, stage, pkg.documents.hits, internal["passages"]
                )
                quotes.extend(spans)
                found.update(satisfied)
    result["quotes"] = quotes
    if quotes:
        result["gaps"] = [g for g in result["gaps"] if g != "Incomplete document evidence"]
    t["released"] = sorted(found)
    for name in names:
        decisions.setdefault(name, "supported" if name in found else "insufficient")
    missing = [f for f, status in decisions.items() if status != "supported"]
    if missing:
        result["gaps"].append("Unresolved evidence: " + ", ".join(missing))
    if blocked or not (result["rows"] or quotes):
        result.update(
            support=original if original in {"clarify", "conflict"} else "insufficient",
            quotes=[],
            rows=[],
            links=[],
            corroboration=[],
        )
        decisions = {k: "withheld" if v == "supported" else v for k, v in decisions.items()}
    elif missing:
        result.update(support="partial", quality="PARTIAL")
    else:
        qualified = bool(quotes) or any(x["decision"] != "eligible" for x in result["rows"])
        result.update(support="supported", quality="QUALIFIED" if qualified else "VERIFIED")
    result["decisions"] = decisions
    result["limitations"] = sorted(
        {
            x.get("reason") or "Qualified comparison inputs"
            for x in result["rows"]
            if x["decision"] == "qualified"
        }
    )
    if result["quotes"]:
        result["limitations"].append("Company statements. Preserve timing and pricing assumptions.")
    t["ms"] = round((perf_counter() - start) * 1000, 1)
    return result, t
