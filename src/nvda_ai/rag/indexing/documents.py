"""Read Notebook 01 manifests or a curated, locally cached public corpus."""

import csv
import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

TICKERS = ("NVDA", "GOOGL", "AMD", "ARM")
COLLECTIONS = tuple(t.lower() + "_collection" for t in TICKERS) + ("shared_industry_collection",)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collection(ticker):
    return ticker.lower() + "_collection" if ticker in TICKERS else COLLECTIONS[-1]


@dataclass(frozen=True)
class Document:
    ticker: str
    form: str
    published: str
    edition: str
    url: str
    sha256: str
    text: str
    period_end: str = ""
    accession: str = ""


def manifest_documents(root: Path, cutoff: date, *, demo: bool):
    output = root / ("cache/notebook01-demo" if demo else "data/processed")
    inputs = root / ("data/samples/offline" if demo else "data/raw")
    with (output / "document_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["synthetic"].lower() != str(demo).lower() or row["collection"] != collection(
                row["ticker"]
            ):
                raise ValueError("Manifest mode or collection mismatch")
            if date.fromisoformat(row["published"]) > cutoff:
                continue
            raw = (root / row["raw_path"]).resolve()
            path = (root / row["text_path"]).resolve()
            if not raw.is_relative_to(inputs.resolve()) or not path.is_relative_to(
                (output / "documents").resolve()
            ):
                raise ValueError("Document path outside selected corpus")
            if digest(raw.read_bytes()) != row["sha256"]:
                raise ValueError("Source changed. Re-run Notebook 01.")
            yield Document(
                row["ticker"],
                row["form"],
                row["published"],
                row["published"],
                row["url"],
                row["sha256"],
                path.read_text(encoding="utf-8"),
                row["period_end"],
                row["accession"],
            )


def article_text(data, row):
    soup = BeautifulSoup(data, "html.parser")
    body = soup.select_one(row["selector"])
    if not body:
        raise ValueError(f"Article selector changed for {row['ticker']}")
    for node in body.select("script,style,nav,footer,aside,button,form"):
        node.decompose()
    blocks = ["# " + row["title"]]
    for element in body.select("h1,h2,h3,h4,p,li,tr"):
        if element.find_parent(["li", "tr"]) or element.find("tr"):
            continue
        text = " ".join(element.stripped_strings)
        if not text:
            continue
        if element.name == "tr":
            text = " | ".join(cell.get_text(" ", strip=True) for cell in element.select("td,th"))
        if element.name.startswith("h") or (
            len(text) < 120
            and element.find(["strong", "b"])
            and element.find(["strong", "b"]).get_text(" ", strip=True) == text
        ):
            text = "## " + text
        blocks.append(text)
    result = "\n\n".join(blocks)
    if len(result) < 500 or row["marker"].casefold() not in result.casefold():
        raise ValueError(f"Unexpected article content for {row['ticker']}")
    return result


def public_documents(root: Path, cutoff: date, *, download=False):
    """Network access is available only through explicit preparation."""
    folder = root / "data/raw/notebook02a"
    with (root / "config/public_documents.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if max(date.fromisoformat(row[x]) for x in ("published", "edition")) > cutoff:
                continue
            ticker = row["ticker"]
            if ticker not in (*TICKERS, "OCI"):
                raise ValueError("Unexpected publisher")
            path = folder / (ticker + ".html")
            if download and not path.exists():
                folder.mkdir(parents=True, exist_ok=True)
                response = httpx.get(row["url"], timeout=40, follow_redirects=True)
                response.raise_for_status()
                article_text(response.content, row)
                path.write_bytes(response.content)
            data = path.read_bytes()
            yield Document(
                ticker,
                "company_article",
                row["published"],
                row["edition"],
                row["url"],
                digest(data),
                article_text(data, row),
            )


def documents(root: Path, mode: str, cutoff: date):
    if mode == "public":
        return list(public_documents(root, cutoff))
    if mode not in ("demo", "local"):
        raise ValueError("Use demo, local or public")
    return list(manifest_documents(root, cutoff, demo=mode == "demo"))
