"""Resolve independently attributable claims from retrieved passages or the demo ledger."""

import json
from collections import defaultdict
from datetime import date
from hashlib import sha256
from types import SimpleNamespace

from .commercial_validation import block, research
from .temporal_events import normalize, observe, registry, relevant, requested, unknown


def ledger(root):
    for row in json.loads(
        (root / "data/samples/commercial/temporal.json").read_text(encoding="utf8")
    ):
        published = date.fromisoformat(row["published"])
        body = row["text"]
        yield (
            SimpleNamespace(
                id=row["id"],
                publisher=row["family"],
                published=published,
                edition=published,
                source_hash=sha256(body.encode()).hexdigest(),
                url="demo://ledger/" + row["id"],
            ),
            body,
            True,
        )


def reconcile(root, question, cutoff, sources, policy):
    if policy not in {"enhanced", "standard", "strict", "diagnostic"}:
        raise ValueError("Unknown policy")
    aliases = registry(root)
    q = normalize(question, aliases)
    wanted = requested(q)
    result = {
        "events": [],
        "quotes": [],
        "conflicts": [],
        "missing": sorted(wanted),
        "status": "insufficient",
    }
    if unknown(q, aliases):
        return {**result, "status": "clarify"}
    if policy == "diagnostic":
        return result
    origins = json.loads((root / "config/commercial_origins.json").read_text(encoding="utf8"))
    groups = defaultdict(dict)
    for hit, body, demo in sources:
        if max(hit.edition, hit.published) > cutoff:
            continue
        origin = (
            origins.get(hit.publisher) if demo and hit.url.startswith("demo://ledger/") else None
        )
        origin = origin or {"family": hit.publisher, "reviewed": False, "independent": False}
        if policy == "strict" and not origin["reviewed"]:
            continue
        for e in observe(hit, body, demo, aliases, origin):
            if relevant(e, q, wanted, aliases):
                groups[e.identity()][(e.source, e.start, e.value)] = e
    for group in groups.values():
        observations = list(group.values())
        first = observations[0]
        if len({e.value for e in observations}) > 1:
            result["conflicts"].append(
                {
                    "stage": first.stage,
                    "contract": first.contract,
                    "sources": [e.source for e in observations],
                }
            )
            continue
        verified = len({e.family for e in observations}) >= 2 and any(
            e.independent for e in observations
        )
        if policy == "strict" and not verified:
            continue
        refs = [e.source for e in observations]
        result["events"].append(
            dict(**first.model_dump(), publisher=first.attribution, sources=refs, verified=verified)
        )
        for e in observations:
            result["quotes"].append(
                dict(
                    passage=e.source,
                    facets=[e.stage],
                    publisher=e.attribution,
                    **e.model_dump(
                        include={
                            "url",
                            "sha256",
                            "published",
                            "edition",
                            "start",
                            "end",
                            "text",
                            "family",
                            "independent",
                        }
                    ),
                )
            )
    result["missing"] = sorted(wanted - {e["stage"] for e in result["events"]})
    if result["events"]:
        result["status"] = "partial" if result["missing"] or result["conflicts"] else "supported"
    elif result["conflicts"]:
        result["status"] = "conflict"
    return result


def retrieve(root, question, cutoff, mode, library, *, policy):
    def resolve(r, t):
        wanted = requested(question)
        if not wanted or r["route"] != "documents" or r["support"] in {"clarify", "conflict"}:
            return
        sources = (
            (h, x["passages"][h.id], pkg.synthetic)
            for pkg, x in t["branches"]
            if pkg.documents
            for h in pkg.documents.hits
            if h.classification == "announcement"
        )
        out = reconcile(root, question, cutoff, sources, policy)
        if "received" in wanted and r["stage"] == "shipped":
            r["stage"] = "received"
        if out["status"] == "clarify":
            block(r, "clarify", "Unrecognized party")
            return
        replaced = {
            "volume",
            "schedule",
            "gpus",
            "cpus",
            "transaction",
            "discount",
            "planned volume",
        }
        decisions = {k: v for k, v in r["decisions"].items() if k not in replaced}
        quotes = [q for q in r["quotes"] if not set(q["facets"]) & replaced]
        for name in sorted(wanted):
            decisions[name] = "insufficient" if name in out["missing"] else "supported"
        if "schedule" in r["facets"]:
            decisions["schedule"] = (
                "supported"
                if any(
                    e["period"]
                    and (e["period"]["end"] - e["period"]["start"]).days in range(88, 93)
                    for e in out["events"]
                )
                else "insufficient"
            )
        r.update(
            events=out["events"],
            quotes=quotes + out["quotes"],
            decisions=decisions,
            facets=list(decisions),
            gaps=[],
            conflicts=out["conflicts"],
        )
        missing = [k for k, v in decisions.items() if v != "supported"]
        if not r["quotes"]:
            block(r, out["status"], "No releasable attributed event")
        else:
            if missing or out["conflicts"]:
                r["gaps"].append("Unresolved claims " + str(missing + out["conflicts"]))
            r.update(
                support="partial" if r["gaps"] else "supported",
                quality="PARTIAL" if r["gaps"] else "QUALIFIED",
                limitations=[
                    "Synthetic exercise."
                    if mode == "DEMO"
                    else "Issuer statement. Preserve stage and period."
                ],
            )
        t["released"] = sorted(k for k, v in decisions.items() if v == "supported")

    return research(root, question, cutoff, mode, library, policy=policy, event_resolver=resolve)
