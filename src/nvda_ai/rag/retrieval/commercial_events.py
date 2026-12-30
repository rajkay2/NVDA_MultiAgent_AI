"""Bounded English commercial relations. Bind roles within one clause."""

import re
from calendar import month_name
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Stage = Literal[
    "announced",
    "planned",
    "ordered",
    "shipped",
    "deployed",
    "operational",
    "configuration",
    "transaction",
    "rental",
    "discount",
]


class Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    stage: Stage
    product: str
    buyer: str | None = None
    seller: str | None = None
    system: str | None = None
    value: Decimal = Field(ge=0)
    unit: str
    price_basis: Literal["paid", "quoted", "negotiated"] | None = None
    period: str | None = None
    source: str
    publisher: str
    published: date
    edition: date
    url: str
    sha256: str
    start: int
    end: int
    text: str
    synthetic: bool


PARTIES = {
    k.lower(): k
    for k in [
        "Oracle",
        "Amazon",
        "Meta",
        "Microsoft",
        "Google",
        "AMD",
        "NVIDIA",
        "Arm",
        "CoreWeave",
    ]
}
PARTIES.update(oci="Oracle", aws="Amazon", alphabet="Google")
ACTOR = r"\b(?:" + "|".join(PARTIES) + r")\b"
PRODUCT = r"\b(?:[A-Z]{1,8}\d{2,5}[A-Z]*|Blackwell|Grace|Ironwood|Neoverse)\b"
UNIT = r"(?:GPU|TPU|CPU|rack|server)"
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
PERIOD = rf"\b(?:(?:Q[1-4]|{MONTH})\s+)?20\d\d\b"
REQUESTS = {
    "ordered": r"order(?:s|ed)?|contracted|binding contract",
    "shipped": r"ship(?:ped|ments?|ping)?|deliver(?:ed|y|ies)?|receiv(?:e|ed)|take delivery of|took delivery of",
    "deployed": r"install(?:ed|ations?)?|deployed|actual deployment",
    "operational": r"operational|in production|(?:put )?into service|in service",
    "planned": r"planned|expected deployment|forecast|projected",
    "announced": r"announc(?:e|ed|ement)|initial deployment",
    "transaction": r"purchase price|paid|pay|exact price|transaction price|negotiated price|selling price",
    "rental": r"rental|hourly|per hour",
    "discount": r"discount",
}


def stages(question):
    result = {
        s
        for s, pat in REQUESTS.items()
        if re.search(r"\b(?:" + pat + r")\b", question, re.IGNORECASE)
    }
    if "discount" in result and not re.search(r"shipment|deliver|ship\b", question, re.IGNORECASE):
        result.discard("shipped")
    if not re.search(r"volume|how many|deploy|ship|order", question, re.IGNORECASE):
        result.discard("announced")
    if "planned" in result:
        result.discard("announced")
    if (
        not result
        and re.search(
            r"\b(?:contains?|includes?|are in|per rack|per server)\b", question, re.IGNORECASE
        )
        and re.search(UNIT, question, re.IGNORECASE)
    ):
        result.add("configuration")
    return result


def party(name):
    return PARTIES[name.lower()] if name else None


def names(text):
    return {party(p) for p in re.findall(ACTOR, text, re.IGNORECASE)}


def products(text):
    return {
        p.upper()
        for p in re.findall(PRODUCT, text, re.IGNORECASE)
        if not re.fullmatch(r"[FC]Y\d{4}", p, re.IGNORECASE)
    }


def matches(event, question, requested):
    if event.stage not in requested:
        return False
    ids = products(question)
    labels = {event.product.upper()} | products(event.system or "")
    if event.stage == "configuration":
        ids -= {"BLACKWELL", "GRACE"} - {event.product.upper()}
    if not ids <= labels:
        return False
    units = {u.lower() for u in re.findall(r"\b(" + UNIT + r")s?\b", question, re.IGNORECASE)}
    if (
        units
        and event.unit.lower() not in units
        and event.unit in {"GPU", "CPU", "TPU", "rack", "server"}
    ):
        return False
    actors = names(question)
    roles = {event.buyer, event.seller}
    if event.stage == "configuration":
        roles.add(
            party(event.publisher)
            if event.publisher.lower() in PARTIES
            else {"NVDA": "NVIDIA", "GOOGL": "Google"}.get(event.publisher)
        )
    if not actors <= roles:
        return False
    for prep, role in [("from", event.seller), ("to", event.buyer)]:
        m = re.search(r"\b" + prep + r"\s+(" + ACTOR + r")", question, re.IGNORECASE)
        if m and party(m[1]) != role:
            return False
    actor = re.search(
        r"("
        + ACTOR
        + r")\s+(ship(?:ped)?|deliver(?:ed)?|receive[d]?|order(?:ed)?|pay|paid|install(?:ed)?|take delivery)\b",
        question,
        re.IGNORECASE,
    )
    if actor:
        outbound = event.stage == "shipped" and re.search(
            r"\b(?:ship|shipped|deliver|delivered)\b", question, re.IGNORECASE
        )
        role = event.seller if outbound else event.buyer
        if party(actor[1]) != role:
            return False
    when = re.search(PERIOD, question, re.IGNORECASE)
    if when and when[0].lower() not in (event.period or "").lower():
        return False
    month = re.search(r"\b" + MONTH + r"\b", question, re.IGNORECASE)
    return not month or month[0].lower() in (event.period or "").lower()


QUANTITY = rf"(?P<n>{NUMBER}) (?P<product>{PRODUCT}) (?P<unit>{UNIT})s?\b"
ACTIONS = rf"(?P<actor>{ACTOR}) (?:has )?(?P<verb>ordered|received|took delivery of|installed|deployed|put|shipped|delivered|plans to deploy) {QUANTITY}(?: (?P<prep>to|from) (?P<other>{ACTOR}))?"
CASH = rf"(?P<actor>{ACTOR}) (?P<verb>paid|quoted) \$(?P<n>{NUMBER}(?:\.\d+)?) (?:per (?P<basis>unit|hour) )?for (?P<product>{PRODUCT})(?: from (?P<other>{ACTOR}))?"
DISCOUNT = rf"(?P<actor>{ACTOR}) (?:received|negotiated) (?:a )?(?P<n>\d+(?:\.\d+)?)% discount on (?P<product>{PRODUCT})(?: from (?P<other>{ACTOR}))?"
CONFIG = rf"Each (?P<system>{PRODUCT} (?:rack|server)) (?:contains|includes) {QUANTITY}"
VERBS = {
    "ordered": "ordered",
    "received": "shipped",
    "took delivery of": "shipped",
    "installed": "deployed",
    "deployed": "deployed",
    "put": "operational",
    "shipped": "shipped",
    "delivered": "shipped",
    "plans to deploy": "planned",
}


def parse(hit, body, synthetic):
    """Return spans in normalized text. Uncertain or unbound amounts are withheld."""
    events = []

    def emit(
        stage, product, value, unit, *, buyer=None, seller=None, system=None, price_basis=None
    ):
        when = re.search(PERIOD, clause, re.IGNORECASE)
        period = when[0] if when else None
        if stage not in {"announced", "planned"} and period:
            first = period.split()[0].title()
            month = (
                list(month_name).index(first)
                if first in month_name
                else (int(first[1]) * 3 - 2 if first.startswith("Q") else 1)
            )
            if date(int(period[-4:]), month, 1) > hit.edition:
                return
        events.append(
            Event(
                stage=stage,
                product=product,
                value=Decimal(value.replace(",", "")),
                unit=unit,
                price_basis=price_basis,
                buyer=buyer,
                seller=seller,
                system=system,
                period=period,
                source=hit.id,
                publisher=hit.publisher,
                published=hit.published,
                edition=hit.edition,
                url=hit.url,
                sha256=hit.source_hash,
                start=start,
                end=end,
                text=body[start:end],
                synthetic=synthetic,
            )
        )

    for m in re.finditer(r".+?(?:(?<!\d)\.|\.(?!\d)|[!?;\n]|\bwhile\b|$)", body, re.IGNORECASE):
        clause = m[0].strip()
        if not clause:
            continue
        start = m.start() + len(m[0]) - len(m[0].lstrip())
        end = m.end()
        clause = re.sub(r"\s*while$", "", clause, flags=re.IGNORECASE)
        end = start + len(clause)
        if re.search(
            r"\b(?:not|never|denied|no|might|would|could|estimated|allegedly|rumored|if|unconfirmed|may (?:have|ship|pay|order|receive|deliver))\b",
            clause,
            re.IGNORECASE,
        ):
            continue
        announcement = re.search(
            rf"(?P<product>{PRODUCT}) (?:Series )?GPUs.{{0,32}}initial deployment of (?P<n>{NUMBER}) GPUs",
            clause,
            re.IGNORECASE,
        )
        if announcement and re.search(r"\bwill be\b", clause, re.IGNORECASE):
            buyer = re.search(r"(" + ACTOR + r").{0,60}will be", clause, re.IGNORECASE)
            seller = re.search(
                r"(" + ACTOR + r") (?:Instinct™? )?" + re.escape(announcement["product"]),
                clause,
                re.IGNORECASE,
            )
            for stage in ("announced", "planned"):
                emit(
                    stage,
                    announcement["product"],
                    announcement["n"],
                    "GPU",
                    buyer=party(buyer[1]) if buyer else None,
                    seller=party(seller[1]) if seller else None,
                )
            continue
        if re.search(
            r"\b(?:expects?|will|forecast|projected|proposed|anticipated)\b", clause, re.IGNORECASE
        ):
            continue
        action = re.match(ACTIONS, clause, re.IGNORECASE)
        cash = re.match(CASH, clause, re.IGNORECASE)
        discount = re.match(DISCOUNT, clause, re.IGNORECASE)
        config = re.match(CONFIG, clause, re.IGNORECASE)
        if action:
            verb = action["verb"].lower()
            outbound = verb in {"shipped", "delivered"}
            if verb == "put" and "into service" not in clause.lower():
                continue
            if action["prep"] and action["prep"].lower() != ("to" if outbound else "from"):
                continue
            actor, other = party(action["actor"]), party(action["other"])
            unit = action["unit"].lower()
            emit(
                VERBS[verb],
                action["product"],
                action["n"],
                unit.upper() if unit.endswith("pu") else unit,
                buyer=other if outbound else actor,
                seller=actor if outbound else other,
            )
        elif discount and Decimal(discount["n"]) <= 100:
            emit(
                "discount",
                discount["product"],
                discount["n"],
                "%",
                buyer=party(discount["actor"]),
                seller=party(discount["other"]),
                price_basis="negotiated",
            )
        elif cash:
            buyer = party(cash["actor"])
            hourly = (cash["basis"] or "").lower() == "hour"
            if cash["verb"].lower() == "paid" and not hourly:
                emit(
                    "transaction",
                    cash["product"],
                    cash["n"],
                    "USD/unit" if cash["basis"] else "USD",
                    buyer=buyer,
                    price_basis="paid",
                    seller=party(cash["other"]),
                )
            elif hourly:
                paid = cash["verb"].lower() == "paid"
                emit(
                    "rental",
                    cash["product"],
                    cash["n"],
                    "USD/hour",
                    seller=party(cash["other"]) if paid else buyer,
                    buyer=buyer if paid else None,
                    price_basis=cash["verb"].lower(),
                )
        elif config:
            emit(
                "configuration",
                config["product"],
                config["n"],
                config["unit"].upper(),
                system=config["system"],
            )
        elif re.match(r"It (?:combines|includes)", clause, re.IGNORECASE):
            previous = body[:start].rstrip().rstrip(".")
            start = max(previous.rfind(". "), previous.rfind(".\n")) + 2
            if start == 1:
                start = 0
            system = body[start : m.start()].strip()
            if products(system):
                for n, product, unit in re.findall(
                    rf"({NUMBER}) ({PRODUCT}) (GPU|CPU)s\b", clause, re.IGNORECASE
                ):
                    emit("configuration", product, n, unit, system=system)
    return events
