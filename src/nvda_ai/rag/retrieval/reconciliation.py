"""Compare explicit duration columns. Trust independent origins only when reviewed."""

import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .replay import identity


@dataclass(frozen=True)
class Cell:
    issuer: str
    tag: str
    start: date | None
    end: date | None
    scope: str
    unit: str
    value: Decimal
    accession: str
    origin: str
    independent: bool = False


def cells(hit, text, fixture):
    """Header syntax: Metric | USD millions 2024-01-01/2024-03-31 consolidated | ..."""
    columns = []
    info = fixture.get(hit.accession, {})
    pinned = (info.get("issuer"), info.get("sha256"), info.get("end")) == (
        hit.publisher,
        hit.source_hash,
        hit.period_end,
    )
    for line in text.splitlines():
        tag, *values = [x.strip() for x in line.strip().strip("|").split("|")]
        if tag.lower() == "metric":
            columns = values
            continue
        if not columns or len(values) != len(columns):
            continue
        for column, value in zip(columns, values, strict=True):
            m = re.fullmatch(
                r"([A-Z]{3})(?: (thousands|millions|billions))?(?: (\d{4}-\d\d-\d\d)/(\d{4}-\d\d-\d\d) (\w+))?",
                column,
            )
            if not m or not re.fullmatch(
                r"(?:-?\$?\d[\d,]*(?:\.\d+)?|\(\$?\d[\d,]*(?:\.\d+)?\))", value
            ):
                continue
            unit, scale, start, end, scope = m.groups()
            if not start and pinned:
                start, end, scope = info["start"], info["end"], info["scope"]
            raw = value.strip("()").replace("$", "")
            if "," in raw and not re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", raw):
                continue
            amount = Decimal(raw.replace(",", "")) * (-1 if value.startswith("(") else 1)
            amount *= {None: 1, "thousands": 1000, "millions": 10**6, "billions": 10**9}[scale]
            try:
                yield Cell(
                    hit.publisher,
                    tag,
                    date.fromisoformat(start) if start else None,
                    date.fromisoformat(end) if end else None,
                    scope or "unknown",
                    unit,
                    amount,
                    hit.accession,
                    hit.url,
                )
            except ValueError:
                continue


def classify(source, scope, cell):
    if (cell.issuer, cell.tag) != (source.ticker, source.tag):
        return "insufficient"
    if not cell.start or not cell.end or cell.scope == "unknown" or not source.period_start:
        return "partial"
    if (cell.start, cell.end, cell.unit, cell.scope) != (
        source.period_start,
        source.period_end,
        source.unit,
        scope,
    ):
        return "incomparable"
    if source.amount != cell.value:
        return "conflict"
    if cell.accession and cell.accession == source.accession:
        return "same filing match"
    if (
        cell.independent
        and cell.origin
        and cell.origin != source.source_url
        and cell.accession != source.accession
    ):
        return "independent corroboration"
    return "partial"


MATCHES = {"same filing match", "independent corroboration"}


def reconcile(root, pkg, audit, texts):
    fixture = (
        json.loads((root / "data/samples/engineering/filing_periods.json").read_text())
        if pkg.synthetic
        else {}
    )
    entries = [(h, c) for h in pkg.documents.hits for c in cells(h, texts[h.id], fixture)]
    required = {}
    for key in audit.roots:
        if key != "change":
            claim = audit.report.rows[int(key.split("/")[-1])]
            for part in claim.components:
                for s in part.sources:
                    if s.role == "input":
                        required[identity(s)] = (s, claim.scope)
    links = []
    for k, (s, scope) in required.items():
        candidates = []
        for h, cell in entries:
            check = classify(s, scope, cell)
            if check != "insufficient":
                candidates.append(
                    {
                        "source": k,
                        "passage": h.id,
                        "check": check,
                        "url": h.url,
                        "accession": h.accession,
                        "tag": cell.tag,
                        "start": cell.start,
                        "end": cell.end,
                        "unit": cell.unit,
                        "scope": cell.scope,
                    }
                )
        links.extend(candidates or [{"source": k, "check": "insufficient"}])
    return links, len(required)
