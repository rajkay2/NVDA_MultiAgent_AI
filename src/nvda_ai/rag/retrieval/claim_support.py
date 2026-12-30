"""Bounded evidence rules over verbatim, attributable article excerpts."""

import re

from .facet_ranking import authors
from .facets import evidence

PRODUCT = r"\b(?:[a-z]{1,8}\d{1,5}[a-z]*|Ironwood|Blackwell|Neoverse)\b"
STAGES = {
    "operational": r"operational|in production|in service",
    "deployed": r"\b(?:deployed|installed)\b|actual deployment",
    "shipped": r"shipment|shipped|delivered|received|deliveries|actually receive|actual (?:unit )?volume",
    "ordered": r"\border(?:ed|s)?\b|binding contract|contracted",
    "planned": r"planned|expected|forecast|projected",
    "announced": r"announc|initial deployment",
}
PROOFS = {
    "ordered": r"(?:placed (?:a |an )?(?:binding )?order for|ordered|contracted for)",
    "shipped": r"(?:has shipped|shipped|delivered|received)",
    "deployed": r"(?:installed|deployed)",
    "operational": r"(?:operational|in service|in production)",
}
PRICE = r"purchase price|paid|exact price|negotiated price|transaction price|selling price"
FUTURE = r"\b(?:will|expects?|anticipated|plans?|planned|forecast|projected|could|may|would|proposed|not|never)\b"


def required(question, req):
    names = list(req.facets)
    if re.search(PRICE, question, re.IGNORECASE) and "transaction" not in names:
        names.append("transaction")
    if re.search("independent corroboration", question, re.IGNORECASE):
        names.append("independence")
    if re.search(
        r"how many|shipments?|deliveries|deployment|deployed|ordered|installed|operational|shipped|delivered",
        question,
        re.IGNORECASE,
    ) and not set(names) & {"gpus", "cpus", "volume", "schedule"}:
        names.append("volume")
    stage = None
    if "volume" in names or "schedule" in names:
        stage = next(
            (s for s, pattern in STAGES.items() if re.search(pattern, question, re.IGNORECASE)),
            "announced",
        )
        if stage in PROOFS and re.search(r"announced|planned|forecast", question, re.IGNORECASE):
            names.append("planned volume")
    elif "transaction" in names or "discount" in names:
        stage = "transaction"
    elif "pricing basis" in names:
        stage = "assumption"
    return names, stage


def anchors(q):
    return {
        s.lower()
        for s in re.findall(PRODUCT, q, re.IGNORECASE)
        if not re.fullmatch(r"(?:Q[1-4]|[FC]Y\d{4})", s, re.IGNORECASE)
    }


def stage_supported(name, stage, text):
    if name == "planned volume":
        return bool(
            re.search(r"\b(?:will|plan\w*|expect\w*|forecast|announc\w*)\b", text, re.IGNORECASE)
        )
    if name in {"volume", "schedule"}:
        if stage in PROOFS:
            return bool(
                re.search(PROOFS[stage], text, re.IGNORECASE)
                and re.search(r"\b[\d,]+ (?:\w+ )?GPUs\b", text, re.IGNORECASE)
                and not re.search(FUTURE, text, re.IGNORECASE)
            )
        if stage == "planned":
            return bool(re.search(r"\b(?:will|plan\w*|expect\w*|forecast)\b", text, re.IGNORECASE))
        return bool(re.search(r"initial deployment|announc", text, re.IGNORECASE))
    if name in {"transaction", "discount"}:
        return bool(
            re.search(r"paid|purchased|received|negotiated", text, re.IGNORECASE)
            and not re.search(FUTURE + "|assumptions?|estimat|pricing for", text, re.IGNORECASE)
        )
    return True


def windows(body, req, stage):
    found = evidence(body, req)
    if stage in PROOFS:
        if "volume" in found and re.search(
            r"announced|planned|forecast", req.plans[0].question, re.IGNORECASE
        ):
            found["planned volume"] = found["volume"]
        found.pop("volume", None)
        for m in re.finditer(r"[^.!?\n]+(?:[.!?]|$)", body):
            if stage_supported("volume", stage, m[0]):
                found["volume"] = m.span()
                break
    return found


def contextualize(body, start, end, needed):
    """Keep adjacent antecedents with a claim, without borrowing distant product labels."""
    quote = body[start:end]
    if needed - anchors(quote) or re.match(r"\s*(?:it|this|they)\b", quote, re.IGNORECASE):
        previous = body[:start].rstrip().rstrip(".")
        start = max(previous.rfind(". "), previous.rfind(".\n")) + 2
        if start == 1:
            start = 0
    return start, end


def excerpts(req, names, stage, hits, texts):
    query = req.plans[0].question
    needed = anchors(query)
    publishers = authors(query)
    selected = {}
    for h in hits:
        if h.classification != "announcement" or (publishers and h.publisher not in publishers):
            continue
        body = texts[h.id]
        for name, (start, end) in windows(body, req, stage).items():
            if name in selected or name not in names:
                continue
            sentence = body[start:end]
            if not stage_supported(name, stage, sentence):
                continue
            if name in {"transaction", "discount"} or (name == "volume" and stage in PROOFS):
                buyers = re.findall(
                    r"\b(?:Meta|Microsoft|Amazon|AWS|Oracle|OCI|CoreWeave)\b", query, re.IGNORECASE
                )
                if any(
                    not re.search(r"\b" + buyer + r"\b", sentence, re.IGNORECASE)
                    for buyer in buyers
                ):
                    continue
            if req.horizon and str(req.horizon) not in sentence:
                continue
            if name in {
                "volume",
                "models",
                "transaction",
                "discount",
                "planned volume",
            } and not needed <= anchors(sentence):
                continue
            start, end = contextualize(body, start, end, needed)
            quote = body[start:end]
            if len(quote) > 900 or name not in windows(quote, req, stage):
                continue
            # Software versions may be established by a second passage in the same article.
            if not needed <= anchors(quote) and not (name == "version" and "stack" in names):
                continue
            selected[name] = {
                "passage": h.id,
                "publisher": h.publisher,
                "url": h.url,
                "sha256": h.source_hash,
                "published": h.published,
                "edition": h.edition,
                "start": start,
                "end": end,
                "text": quote,
            }
    if (
        "stack" in names
        and "version" in selected
        and (
            "stack" not in selected or selected["version"]["sha256"] != selected["stack"]["sha256"]
        )
    ):
        del selected["version"]
    quotes = {}
    for name, x in selected.items():
        k = x["passage"], x["start"], x["end"]
        quotes.setdefault(k, {**x, "facets": []})["facets"].append(name)
    return list(quotes.values()), set(selected)
