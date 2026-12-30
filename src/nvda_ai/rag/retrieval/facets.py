"""Bounded question decomposition and extractive public evidence rules for 02C.3."""

import re
from dataclasses import dataclass
from datetime import date

from .intent import ALIASES
from .research_plan import ResearchPlan, make_plan

# A query trigger and the required text in a single verbatim passage window.
RULES = {
    "stack": (r"software stack", r"MI\d+\w*.{0,300}ROCm"),
    "version": (r"version", r"ROCm\s+\d+"),
    "sizes": (r"configurations", r"\d[\d,]* chip configuration.{0,40}\d[\d,]* chip configuration"),
    "memory": (r"memory capacity", r"\d+ GB per chip"),
    "bandwidth": (r"bandwidth", r"bandwidth.{0,50}\d+\.\d+ TB/s per chip"),
    "efficiency": (
        r"per.watt",
        r"CSS N\d.{0,120}\d+% higher performance-per-watt compared to.{0,30}CSS N\d",
    ),
    "models": (r"gpu models", r"MI\d+ Series.{0,60}MI\d+X and MI\d+X"),
    "gpus": (r"blackwell gpus", r"\d+ Blackwell GPUs"),
    "cpus": (r"grace cpus", r"\d+ Grace CPUs"),
    "pricing basis": (r"pricing assumptions", r"current pricing.{0,90}website"),
    "estimate": (r"pricing assumptions", r"expected .{0,50}cloud instance pricing"),
    "volume": (r"volume|how many MI\d+", r"MI\d+.{0,90}initial deployment of [\d,]+ GPUs"),
    "schedule": (r"start quarter|when", r"starting in (?:calendar )?Q\d 20\d\d"),
    "discount": (r"discount", r"(?:discount of \d+%|\d+% discount)"),
    "transaction": (r"exact price|paid|purchase price", r"(?:paid|purchase price of) \$[\d,]+"),
    "target": (r"efficiency goal", r"20\d\d goal.{0,60}\d+x.{0,80}20\d\d base year"),
}


@dataclass(frozen=True)
class Request:
    plans: list[ResearchPlan]
    facets: list[str]
    horizon: int | None
    route: str


def plan_question(question, cutoff: date, mode="DEMO"):
    q = question.strip().rstrip("?")
    clauses = re.split(
        r"\s+(?:with|and|using)\s+(?=(?:the |supporting )?(?:filings?|announcements?|roadmap)\b)",
        q,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    financial = bool(
        re.search(
            r"\brevenues?\b|R&D|research and development|margin|cash flow|capex|income|profit|sales|earnings|inventory|assets|debt|expenses?|eps",
            clauses[0],
            re.IGNORECASE,
        )
    )
    finance = clauses[0] if financial else ""
    docs = clauses[1] if financial and len(clauses) > 1 else "" if financial else q
    pub = re.search(r"\b(?:published|issued|announced) (?:in )?(20\d\d)", docs, re.IGNORECASE)
    horizon = re.search(
        r"\b(?:for|by|starting in|targeting) (?:Q[1-4] )?(20\d\d)", docs, re.IGNORECASE
    )
    year = int(pub[1]) if pub else None
    forecast = int(horizon[1]) if horizon else None
    facets = [
        name for name, (pattern, _) in RULES.items() if re.search(pattern, docs, re.IGNORECASE)
    ]
    issuers = [
        t
        for t, pat in ALIASES.items()
        if re.search(r"\b(?:" + pat + r")\b", finance, re.IGNORECASE)
    ]
    filing = bool(re.search(r"\bfilings?\b", docs, re.IGNORECASE))
    if filing:
        facets.append("filing")
        docs = " ".join(issuers) + " filing Revenues ResearchAndDevelopmentExpense"
    strategy = (
        "MMR"
        if re.search("across passages|diverse|overview", docs, re.IGNORECASE)
        else "Protected"
        if len(facets) > 1 or filing
        else "BM25-clean"
        if re.search(r"\b[A-Z]+\d+[A-Z]*\b", docs) and "models" in facets
        else "F"
    )
    issue = ""
    explicit = re.search(
        r"\bQ([1-4]) FY(\d{4}) (?:vs\.?|versus|compared (?:to|with)) Q([1-4]) FY(\d{4})\b",
        finance,
        re.IGNORECASE,
    )
    if explicit:
        a, y, b, z = map(int, explicit.groups())
        distance = 4 * (y - z) + a - b
        cadence = {1: "QoQ", 4: "YoY"}.get(distance)
        if not cadence or re.search(r"\b(?:YoY|QoQ)\b", finance, re.IGNORECASE):
            issue = "Specify one adjacent or year-over-year pair"
        else:
            finance = (
                finance[: explicit.start()] + f"Q{a} FY{y} {cadence}" + finance[explicit.end() :]
            )
    parts = [finance]
    if len(issuers) > 1 and (
        filing
        or re.search(r"YoY|QoQ|growth|year.over.year|quarter.over.quarter", finance, re.IGNORECASE)
    ):
        names = "|".join(ALIASES[t] for t in issuers)
        rest = re.sub(
            r"\b(?:" + names + r"|compare|vs|versus)\b", " ", finance, flags=re.IGNORECASE
        )
        rest = re.sub(r"^\s*and\b", " ", rest, flags=re.IGNORECASE)
        parts = [t + " " + rest for t in issuers]
    plans = []
    for part in parts:
        # Keep forecast years out of the older implicit publication-year parser.
        p = make_plan(
            part,
            cutoff,
            mode=mode,
            documents="evidence" if docs else "",
            publication_year=year,
            strategy=strategy,
        )
        query = (
            part.split()[0] + " filing Revenues ResearchAndDevelopmentExpense"
            if filing and len(parts) > 1
            else docs
        )
        plans.append(
            p.model_copy(update={"question": q, "documents": query, "issue": issue or p.issue})
        )
    return Request(
        plans,
        facets,
        forecast,
        "mixed" if docs and financial else "financial" if financial else "documents",
    )


def evidence(text, request):
    """Return complete matching sentences with offsets into the normalized index."""
    hits = {}
    for name in request.facets:
        if name not in RULES:
            continue
        match = re.search(RULES[name][1], text, re.IGNORECASE | re.DOTALL)
        if not match:
            continue
        start = max(text.rfind(". ", 0, match.start()), text.rfind(".\n", 0, match.start())) + 2
        start = 0 if start == 1 else start
        stop = re.search(r"\.(?=\s|$)", text[match.end() :])
        end = match.end() + stop.end() if stop else len(text)
        quote = text[start:end]
        if request.horizon and str(request.horizon) not in quote:
            continue
        if (
            request.horizon
            and name in {"volume", "schedule"}
            and not re.search(
                rf"starting in (?:calendar )?(?:Q\d )?{request.horizon}\b", quote, re.IGNORECASE
            )
        ):
            continue
        hits[name] = (start, end)
    return hits


def extract(request, hits, texts):
    full = set()
    released = set()
    quotes = []
    for h in hits:
        if h.classification != "announcement":
            continue
        body = texts[h.id]
        found = evidence(body, request)
        full.update(found)
        for start, end in sorted(set(found.values())):
            if end - start > 900:
                continue
            quote = body[start:end]
            supported = set(evidence(quote, request))
            if supported - released:
                quotes.append(
                    {
                        "passage": h.id,
                        "publisher": h.publisher,
                        "url": h.url,
                        "sha256": h.source_hash,
                        "published": h.published,
                        "edition": h.edition,
                        "start": start,
                        "end": end,
                        "text": quote,
                        "facets": sorted(supported),
                    }
                )
                released.update(supported)
    anchors = set(
        re.findall(
            r"\b(?:MI\d+\w*|B\d+|Ironwood|N[23]|NVL\d+|GB\d+)\b",
            request.plans[0].documents,
            re.IGNORECASE,
        )
    )
    context = " ".join(texts[x["passage"]] for x in quotes)
    if any(not re.search(r"\b" + re.escape(a) + r"\b", context, re.IGNORECASE) for a in anchors):
        return full, set(), []
    return full, released, quotes
