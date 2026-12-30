"""Local ingestion and a rebuildable, cutoff-specific DuckDB snapshot."""

import csv
import hashlib
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

import duckdb
import yaml
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, HttpUrl, ValidationError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .edgar import discover, financial_rows, read_json


class Curated(BaseModel):
    ticker: str
    category: str
    path: str
    url: HttpUrl
    published: date


class Price(BaseModel):
    provider: str
    product: str = Field(min_length=1)
    region: str = Field(min_length=1)
    commitment: str = Field(min_length=1)
    unit: Literal["gpu-hour", "chip-hour", "instance-hour"]
    accelerators: int = Field(gt=0)
    usd: Decimal = Field(gt=0, max_digits=18, decimal_places=6)
    observed: date
    url: HttpUrl


def extract(path):
    if path.suffix.lower() == ".pdf":
        pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        if not pages or not all(p.strip() for p in pages):
            raise ValueError("PDF contains a page without text. Review for OCR.")
        return "\n\n".join(f"[Page {i}]\n{p}" for i, p in enumerate(pages, 1))
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Expected PDF or HTML")
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for node in soup.find_all(["script", "style", "noscript", "ix:header", "ix:hidden"]):
        node.decompose()
    for tr in soup.find_all("tr"):
        tr.replace_with(
            "\n" + " | ".join(c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])) + "\n"
        )
    text = soup.get_text("\n", strip=True)
    if not text:
        raise ValueError("No visible text")
    return text


def records(path):
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as src:
            yield from csv.DictReader(src)


def ingest(root: Path, cutoff: date, *, demo=True):
    root = root.resolve()
    config = yaml.safe_load((root / "config/sources.yaml").read_text())
    raw = root / ("data/samples/offline" if demo else "data/raw")
    out = root / ("cache/notebook01-demo" if demo else "data/processed")
    docs = out / "documents"
    docs.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    entries, facts, prices, issues = [], [], [], []
    texts = {}
    hits = 0

    def document(path, ticker, form, published, url, period=None, accession=None):
        nonlocal hits
        try:
            path = path.resolve()
            if not path.is_relative_to(raw.resolve()):
                raise ValueError("File outside input directory")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            destination = docs / f"v1-{digest}.txt"
            if destination.exists():
                hits += 1
            else:
                text = extract(path)
                tmp = destination.with_suffix(".part")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(destination)
            texts[digest] = destination.relative_to(root).as_posix()
            collection = (
                ticker.lower() + "_collection"
                if ticker in config["companies"]
                else "shared_industry_collection"
            )
            entries.append(
                (
                    ticker,
                    form,
                    period,
                    published,
                    accession,
                    path.relative_to(root).as_posix() if demo else str(url),
                    digest,
                    texts[digest],
                    path.relative_to(root).as_posix(),
                    collection,
                    now,
                    demo,
                )
            )
        except (OSError, ValueError, PyPdfError) as exc:
            issues.append((ticker, path.name, str(exc)))

    for ticker, company in config["companies"].items():
        folder = raw / "companies" / ticker / "sec_filings"
        if not (folder / "submissions.json").exists():
            issues.append((ticker, "submissions", "Missing index"))
        else:
            for f in discover(folder, company, cutoff, config):
                document(
                    folder / f["filename"],
                    ticker,
                    f["form"],
                    f["published"],
                    f["url"],
                    f["period"],
                    f["accession"],
                )
        source = folder / "companyfacts.json"
        if source.exists():
            for fact in financial_rows(read_json(source), ticker, company, config, cutoff):
                facts.append((*fact[:-1], source.relative_to(root).as_posix()) if demo else fact)
        else:
            issues.append((ticker, "companyfacts", "Missing financial facts"))

    for row in records(raw / "curated.csv"):
        try:
            c = Curated(**row)
            if c.published <= cutoff:
                document(raw / c.path, c.ticker, c.category, c.published, c.url)
        except ValidationError as exc:
            issues.append(("curated", str(row.get("path")), str(exc)))
    for row in records(raw / "prices.csv"):
        try:
            p = Price(**row)
            if p.provider not in config["pricing"]:
                raise ValueError("Unknown provider")
            if p.observed <= cutoff:
                prices.append(
                    (
                        p.provider,
                        p.product,
                        p.region,
                        p.commitment,
                        p.unit,
                        p.accelerators,
                        p.usd,
                        p.observed,
                        str(p.url),
                    )
                )
        except ValueError as exc:
            issues.append(("pricing", str(row.get("provider")), str(exc)))
    if not entries and not facts and not prices:
        raise ValueError("No eligible records. Check cutoff, input files and source folders.")

    database = out / "research.duckdb"
    with duckdb.connect(str(database)) as db:
        db.execute("BEGIN")
        tables = {
            "documents": (
                "ticker varchar, form varchar, period_end date, published date, accession varchar, url varchar, sha256 varchar, text_path varchar, raw_path varchar, collection varchar, ingested_at timestamptz, synthetic boolean",
                entries,
            ),
            "facts": (
                "ticker varchar, metric varchar, kind varchar, period_start date, period_end date, filed date, amount decimal(30,4), unit varchar, accession varchar, form varchar, tag varchar, priority integer, source_url varchar",
                facts,
            ),
            "cloud_prices": (
                "provider varchar, product varchar, region varchar, commitment varchar, unit varchar, accelerators integer, usd decimal(18,6), observed date, url varchar",
                prices,
            ),
            "issues": ("entity varchar, source varchar, reason varchar", issues),
            "snapshot": (
                "cutoff date, synthetic boolean, ingested_at timestamptz",
                [(cutoff, demo, now)],
            ),
        }
        for name, (schema, rows) in tables.items():
            db.execute(f"CREATE OR REPLACE TABLE {name} ({schema})")
            if rows:
                db.executemany(
                    f"INSERT INTO {name} VALUES ({','.join('?' for _ in rows[0])})",
                    list(dict.fromkeys(rows)),
                )
        db.execute("""CREATE OR REPLACE VIEW latest_facts AS
          SELECT * FROM facts QUALIFY row_number() OVER (
          PARTITION BY ticker, metric, kind, period_start, period_end
          ORDER BY filed DESC, priority, accession DESC) = 1""")
        db.execute("CREATE OR REPLACE TABLE issuers(ticker varchar)")
        db.executemany("INSERT INTO issuers VALUES (?)", [(t,) for t in config["companies"]])
        db.execute("""CREATE OR REPLACE VIEW coverage AS
          WITH periods AS (
            SELECT ticker, count(distinct period_end) FILTER (WHERE kind='annual') annual_periods,
            count(distinct period_end) FILTER (WHERE kind='quarter') quarterly_periods
            FROM latest_facts WHERE metric='revenue' GROUP BY ticker
          ), docs AS (SELECT ticker, count(*) filings FROM documents
                     WHERE accession IS NOT NULL GROUP BY ticker)
          SELECT ticker, coalesce(filings,0) filings, coalesce(annual_periods,0) annual_periods,
                 coalesce(quarterly_periods,0) quarterly_periods
          FROM issuers LEFT JOIN periods USING(ticker) LEFT JOIN docs USING(ticker)""")
        db.execute("COMMIT")
        for filename, query in [
            ("document_manifest.csv", "SELECT * FROM documents ORDER BY ticker,published,raw_path"),
            ("issues.csv", "SELECT * FROM issues"),
        ]:
            cursor = db.execute(query)
            with (out / filename).open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([col[0] for col in cursor.description])
                writer.writerows(cursor.fetchall())
    summary = {
        "cutoff": str(cutoff),
        "synthetic": demo,
        "documents": len(set(entries)),
        "unique_texts": len(texts),
        "reused": hits,
        "financial_rows": len(set(facts)),
        "prices": len(set(prices)),
        "issues": len(issues),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return database, summary
