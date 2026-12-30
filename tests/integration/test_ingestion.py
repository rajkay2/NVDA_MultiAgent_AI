"""All fixtures are local. No SEC traffic or hosted model calls."""

import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import httpx
import pytest
import yaml
from pypdf import PdfWriter

from nvda_ai.rag.ingestion import edgar
from nvda_ai.rag.ingestion.edgar import financial_rows, refresh_sec
from nvda_ai.rag.ingestion.pipeline import extract, ingest

ROOT = Path(__file__).resolve().parents[2]
CUTOFF = date(2025, 6, 1)
CONFIG = yaml.safe_load((ROOT / "config/sources.yaml").read_text())


@pytest.fixture
def root():
    # Keep hashed filenames within Windows path limits even with long sandbox TEMP prefixes.
    (ROOT / "cache").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "cache") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "config").mkdir()
        shutil.copy(ROOT / "config/sources.yaml", tmp_path / "config")
        shutil.copytree(ROOT / "data/samples/offline", tmp_path / "data/samples/offline")
        yield tmp_path


def test_snapshot(root):
    path, summary = ingest(root, CUTOFF)
    assert summary["financial_rows"] == 16 and summary["issues"] == 0
    assert ingest(root, CUTOFF)[1]["reused"] == 9
    with duckdb.connect(str(path), read_only=True) as db:
        assert db.sql("select count(*) from latest_facts").fetchone() == (16,)
        assert db.sql("select count(*) from cloud_prices").fetchone() == (4,)
        assert db.sql(
            "select count(*) from coverage where annual_periods=1 and quarterly_periods=1"
        ).fetchone() == (4,)
    _, early = ingest(root, date(2025, 4, 30))
    assert (early["documents"], early["prices"], early["financial_rows"]) == (4, 0, 8)
    assert not (root / "data/processed").exists()


def test_invalid_inputs_and_shared_text(root):
    raw = root / "data/samples/offline"
    with (raw / "curated.csv").open("a") as f:
        f.write("\nOCI,second_reference,example.html,https://example.org/second,2025-05-01\n")
        f.write("OCI,spec,../outside.html,https://example.org/unsafe,2025-05-01\n")
    with (raw / "prices.csv").open("a") as f:
        f.write("\nOCI,X,test,term,instance-hour,0,1,2025-05-01,https://example.org/bad\n")
    _, result = ingest(root, CUTOFF)
    assert result["documents"] == 10 and result["unique_texts"] == 9
    assert result["issues"] == 2 and result["prices"] == 4


def test_revisions_and_ytd(root):
    import json

    source = root / "data/samples/offline/companies/NVDA/sec_filings/companyfacts.json"
    payload = json.loads(source.read_text())
    rows = payload["facts"]["us-gaap"]["Revenues"]["units"]["USD"]
    rows.extend(
        [
            dict(rows[1], filed="2025-06-15", form="10-Q/A", val=99, accn="amended"),
            dict(rows[1], start="2024-10-01", val=123),
        ]
    )
    source.write_text(json.dumps(payload))
    for cutoff, expected in [(CUTOFF, 25), (date(2025, 7, 1), 99)]:
        path, _ = ingest(root, cutoff)
        with duckdb.connect(str(path), read_only=True) as db:
            assert db.sql(
                "select amount from latest_facts where ticker='NVDA' and metric='revenue' and kind='quarter'"
            ).fetchall() == [(expected,)]
            assert db.sql("select count(*) from facts where amount=123").fetchone() == (0,)


def test_source_guards(root):
    with pytest.raises(ValueError, match="CIK mismatch"):
        list(financial_rows({"cik": 1}, "AMD", CONFIG["companies"]["AMD"], CONFIG, CUTOFF))
    with pytest.raises(ValueError, match="SEC_CONTACT_EMAIL"):
        refresh_sec(root, CONFIG, CUTOFF, "")
    pdf = root / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(str(pdf))
    with pytest.raises(ValueError, match="OCR"):
        extract(pdf)
    html = root / "test.html"
    html.write_text("<ix:header>hidden</ix:header><p>fact</p><script>ignore</script>")
    assert extract(html) == "fact"


def test_mock_refresh_and_local_replay(root, monkeypatch):
    """Exercise HTTP selection, incremental downloads and local mode without a live request."""
    raw = root / "data/raw"
    sample = root / "data/samples/offline/companies/AMD/sec_filings"
    requests = []
    config = {**CONFIG, "companies": {"AMD": CONFIG["companies"]["AMD"]}}
    client = httpx.Client

    def respond(request):
        requests.append(request.url.path)
        assert "test@example.org" in request.headers["User-Agent"]
        if "/submissions/" in request.url.path:
            source = sample / "submissions.json"
        elif "/companyfacts/" in request.url.path:
            source = sample / "companyfacts.json"
        else:
            source = next(
                p for p in sample.glob("*.html") if p.stem.replace("-", "") in request.url.path
            )
        return httpx.Response(200, content=source.read_bytes())

    monkeypatch.setattr(
        edgar.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    monkeypatch.setattr(edgar.time, "sleep", lambda _: None)
    for _ in range(2):
        refresh_sec(raw, config, CUTOFF, "test@example.org")
    assert len(requests) == 6
    path, summary = ingest(root, CUTOFF, demo=False)
    assert path.parent == root / "data/processed"
    assert summary["documents"] == 2 and summary["financial_rows"] == 4
    assert summary["issues"] == 6
