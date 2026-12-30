"""Entity-aware, clause-level observations with explicit time, stage and reporting basis."""

import json
import re
from calendar import monthrange
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .commercial_events import NUMBER, PRODUCT, UNIT, products, stages
from .commercial_events import parse as legacy_parse

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
TIME = r"\b(?:(?:" + "|".join(MONTHS) + r"|Q[1-4])\s+)?20\d\d\b"
CONTRACT = r"\bcontract\s+([A-Za-z]+\d+)\b"


class Window(BaseModel):
    model_config = ConfigDict(frozen=True)
    start: date
    end: date

    def contains(self, other):
        return self.start <= other.start <= other.end <= self.end


def window(label):
    words = label.title().split()
    year = int(words[-1])
    if len(words) == 1:
        first, last = 1, 12
    elif words[0].startswith("Q"):
        last = int(words[0][1]) * 3
        first = last - 2
    else:
        first = last = MONTHS.index(words[0]) + 1
    return Window(start=date(year, first, 1), end=date(year, last, monthrange(year, last)[1]))


def registry(root):
    groups = json.loads((root / "config/commercial_entities.json").read_text(encoding="utf8"))
    aliases = {}
    for name, others in groups.items():
        for word in [name, *others]:
            if aliases.setdefault(word.casefold(), name) != name:
                raise ValueError("Ambiguous company alias")
    return aliases


def normalize(text, aliases):
    pattern = r"\b(?:" + "|".join(map(re.escape, sorted(aliases, key=len, reverse=True))) + r")\b"
    return re.sub(pattern, lambda m: aliases[m[0].casefold()], text, flags=re.IGNORECASE)


def parties(text, aliases):
    return {
        v
        for v in set(aliases.values())
        if re.search(r"\b" + re.escape(v) + r"\b", text, re.IGNORECASE)
    }


def unknown(q, aliases):
    for m in re.finditer(r"\b(?:did|does|to|from|by|at)\s+([\w.-]+)", q, re.IGNORECASE):
        token = m[1].rstrip(".")
        if token.casefold() in aliases or token.lower() in {
            "the",
            "a",
            "each",
            "date",
            "its",
            "an",
        }:
            continue
        if token[0].isalpha() and not products(token):
            return token
    for word in re.findall(r"\b[A-Z][a-z]+[A-Z]\w*|\b[A-Z]{2,}\b", q):
        if word.lower() not in aliases and word.upper() not in {
            "GPU",
            "CPU",
            "TPU",
            "USD",
            "HBM",
            "AI",
            "YTD",
        }:
            return word
    return None


class Observation(BaseModel):
    model_config = ConfigDict(frozen=True)
    stage: str
    buyer: str | None = None
    seller: str | None = None
    product: str
    unit: str
    value: Decimal
    period: Window | None = None
    contract: str | None = None
    system: str | None = None
    basis: Literal["incremental", "cumulative", "snapshot", "specification", "price"] = (
        "incremental"
    )
    certainty: Literal[
        "confirmed", "reported", "estimated", "forward-looking", "unconfirmed", "denied"
    ]
    attribution: str
    source: str
    family: str
    independent: bool
    text: str
    start: int
    end: int
    published: date
    edition: date
    url: str
    sha256: str
    synthetic: bool

    def identity(self):
        return (
            self.buyer,
            self.seller,
            self.product,
            self.stage,
            self.unit,
            self.basis,
            self.period,
            self.contract,
            self.system,
        )


def certainty(text):
    for key, words in [
        ("denied", r"not|never|denied|denies|no|didn't"),
        (
            "unconfirmed",
            r"rumou?rs?|rumou?red|unverified|unconfirmed|reportedly|allegedly|may (?:have|ship|order|receive|deliver|pay)|might|could|would|if",
        ),
        ("estimated", r"estimated|roughly|approximately|about"),
        (
            "forward-looking",
            r"will|expects?|plans?|planned|projected|forecast|anticipated|proposed",
        ),
        ("confirmed", r"confirmed|verified"),
    ]:
        if re.search(r"\b(?:" + words + r")\b", text, re.IGNORECASE):
            return key
    return "reported"


def requested(q):
    result = stages(q)
    if (
        re.search(r"\breceiv(?:e|ed)|take delivery|took delivery|receipts?\b", q, re.IGNORECASE)
        and "discount" not in result
    ):
        if not re.search(r"\b(?:ship|shipped|deliver|delivered)\b", q, re.IGNORECASE):
            result.discard("shipped")
        result.add("received")
    if re.search(r"\baccept(?:ed|ance)?\b", q, re.IGNORECASE):
        result.add("accepted")
    if re.search("implied.*rack", q, re.IGNORECASE):
        result.add("configuration")
    return result


def price_unit(q):
    if re.search("implied unit price|total payment|total amount", q, re.IGNORECASE):
        return "USD"
    if re.search(r"per (?:unit|chip|GPU)|unit price|each GPU", q, re.IGNORECASE):
        return "USD/unit"
    if re.search("hourly|per hour", q, re.IGNORECASE):
        return "USD/hour"
    return None


def observe(hit, body, synthetic, aliases, origin):
    actor = (
        r"\b(?:"
        + "|".join(map(re.escape, sorted(set(aliases.values()), key=len, reverse=True)))
        + r")\b"
    )
    verb = r"ordered|received|accepted|shipped|delivered|installed|deployed|put|had|took delivery of|paid|quoted"
    qty = rf"(?P<n>{NUMBER}) (?P<product>{PRODUCT}) (?P<unit>{UNIT})s?\b"
    event = rf"({actor}) (?:has )?({verb}) {qty}(?: (from|to) ({actor}))?"
    cash = rf"({actor}) (paid|quoted) \$({NUMBER}(?:\.\d+)?) (?:per (unit|hour) )?for ({PRODUCT})(?: from ({actor}))?"
    actions = {
        "ordered": "ordered",
        "received": "received",
        "accepted": "accepted",
        "shipped": "shipped",
        "delivered": "shipped",
        "took delivery of": "received",
        "installed": "deployed",
        "deployed": "deployed",
        "put": "operational",
        "had": "operational",
    }

    def make(text, start, end, stage, product, value, unit, buyer=None, seller=None, system=None):
        label = re.search(TIME, text, re.IGNORECASE)
        w = window(label[0]) if label else None
        contract = re.search(CONTRACT, text, re.IGNORECASE)
        basis = "incremental"
        if re.search(r"year to date|year-to-date|YTD|cumulative", text, re.IGNORECASE):
            basis = "cumulative"
            if w:
                w = Window(start=date(w.start.year, 1, 1), end=w.end)
        elif re.search(r"as of", text, re.IGNORECASE):
            basis = "snapshot"
        elif stage == "configuration":
            basis = "specification"
        elif stage in {"transaction", "discount", "rental"}:
            basis = "price"
        return Observation(
            stage=stage,
            product=product,
            value=Decimal(str(value).replace(",", "")),
            unit=unit,
            buyer=buyer,
            seller=seller,
            system=system,
            period=w,
            contract=contract[1].upper() if contract else None,
            basis=basis,
            certainty=certainty(text),
            attribution=hit.publisher,
            source=hit.id,
            family=origin["family"],
            independent=origin["independent"] and origin["reviewed"],
            text=body[start:end],
            start=start,
            end=end,
            published=hit.published,
            edition=hit.edition,
            url=hit.url,
            sha256=hit.source_hash,
            synthetic=synthetic,
        )

    for old in legacy_parse(hit, body, synthetic):
        if old.stage in {"configuration", "announced", "planned", "discount"}:
            yield make(
                old.text,
                old.start,
                old.end,
                old.stage,
                old.product,
                old.value,
                old.unit,
                old.buyer,
                old.seller,
                old.system,
            )
    for m in re.finditer(r".+?(?:(?<!\d)\.|\.(?!\d)|[!?;\n]|$)", body):
        sentence = normalize(m[0].strip(), aliases)
        subject = None
        for part in re.split(
            r"\s+(?:while|but|and)\s+(?=(?:" + actor + "|" + verb + r")\b)",
            sentence,
            flags=re.IGNORECASE,
        ):
            if subject and re.match(r"(?:" + verb + r")\b", part, re.IGNORECASE):
                part = subject + " " + part
            first = re.match(actor, part, re.IGNORECASE)
            subject = aliases[first[0].casefold()] if first else None
            if not subject:
                continue
            a = re.match(event, part, re.IGNORECASE)
            b = re.match(cash, part, re.IGNORECASE)
            if a and a[2].lower() in actions:
                action = a[2].lower()
                if action in {"put", "had"} and not re.search(
                    r"(?:into|in) service", part, re.IGNORECASE
                ):
                    continue
                outbound = action in {"shipped", "delivered"}
                if a[6] and a[6].lower() != ("to" if outbound else "from"):
                    continue
                other = aliases[a[7].casefold()] if a[7] else None
                unit = a["unit"].lower()
                yield make(
                    part,
                    m.start(),
                    m.end(),
                    actions[action],
                    a["product"],
                    a["n"],
                    unit.upper() if unit.endswith("pu") else unit,
                    other if outbound else subject,
                    subject if outbound else other,
                )
            elif b:
                paid = b[2].lower() == "paid"
                hourly = (b[4] or "").lower() == "hour"
                if paid or hourly:
                    yield make(
                        part,
                        m.start(),
                        m.end(),
                        "rental" if hourly else "transaction",
                        b[5],
                        b[3],
                        "USD/hour" if hourly else "USD/unit" if b[4] else "USD",
                        subject if paid else None,
                        (aliases[b[6].casefold()] if b[6] else None) if paid else subject,
                    )


def relevant(e, q, wanted, aliases):
    if e.stage not in wanted:
        return False
    if e.certainty not in {"reported", "confirmed"} and not (
        e.stage in {"planned", "announced"} and e.certainty == "forward-looking"
    ):
        return False
    if e.period and e.period.start > e.published and e.stage not in {"planned", "announced"}:
        return False
    ids = products(q)
    if e.stage == "configuration":
        ids -= {"BLACKWELL", "GRACE"} - {e.product.upper()}
    implied = "implied" in q.lower() and "rack" in q.lower()
    labels = products(e.system or "") | {e.product.upper()}
    if not ids <= labels and not (implied and e.stage == "shipped" and e.product.upper() in ids):
        return False
    units = {x.lower() for x in re.findall(r"\b(" + UNIT + r")s?\b", q, re.IGNORECASE)}
    if (
        units
        and e.unit.lower() in {"gpu", "cpu", "tpu", "rack", "server"}
        and e.unit.lower() not in units
    ):
        return False
    actors = parties(q, aliases)
    roles = {e.buyer, e.seller}
    if e.stage == "configuration":
        roles.add(aliases.get(e.attribution.lower()))
    if not actors <= roles and not (implied and e.stage == "configuration"):
        return False
    for prep, role in [("from", e.seller), ("to", e.buyer)]:
        for name in actors:
            if (
                re.search(r"\b" + prep + r"\s+" + re.escape(name) + r"\b", q, re.IGNORECASE)
                and name != role
                and e.stage != "configuration"
            ):
                return False
    for name in actors:
        if (
            re.search(
                r"\b"
                + re.escape(name)
                + r"\s+(?:pay|paid|accept|receive|take delivery|order|install)\b",
                q,
                re.IGNORECASE,
            )
            and name != e.buyer
        ):
            return False
        if (
            re.search(
                r"\b" + re.escape(name) + r"\s+(?:ship|deliver|shipped|delivered)\b",
                q,
                re.IGNORECASE,
            )
            and name != e.seller
            and e.stage != "configuration"
        ):
            return False
    if e.stage in {"transaction", "rental"} and price_unit(q) and e.unit != price_unit(q):
        return False
    ref = re.search(CONTRACT, q, re.IGNORECASE)
    if ref and ref[1].upper() != e.contract:
        return False
    periods = [window(m[0]) for m in re.finditer(TIME, q, re.IGNORECASE)]
    if periods:
        if not e.period:
            return False
        if e.basis in {"cumulative", "snapshot"}:
            return any(w.end == e.period.end for w in periods)
        return any(w.contains(e.period) for w in periods)
    for i, month in enumerate(MONTHS, 1):
        if re.search(r"\b" + month + r"\b", q, re.IGNORECASE) and (
            not e.period or e.period.end.month != i
        ):
            return False
    return True
