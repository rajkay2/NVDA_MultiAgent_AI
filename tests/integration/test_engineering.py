"""Synthetic acceptance checks for 01B."""

import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pytest

from nvda_ai.rag.ingestion.engineering import build
from nvda_ai.rag.ingestion.pipeline import ingest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def workspace():
    (ROOT / "cache").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "cache") as tmp:
        root = Path(tmp)
        shutil.copytree(ROOT / "config", root / "config")
        shutil.copytree(ROOT / "data/samples", root / "data/samples")
        ingest(root, date(2025, 6, 1))
        yield root


def test_engineering(workspace):
    path = build(workspace)
    assert build(workspace) == path
    with duckdb.connect(str(path), read_only=True) as db:
        assert db.sql(
            "select ticker,amount,len(input_accessions) from derived_facts"
        ).fetchall() == [("NVDA", 32, 4)]
        assert db.sql("select difference from reconciliation where ticker='AMD'").fetchone() == (
            -1,
        )
        assert db.sql(
            "select count(*) from trailing_twelve_months where needs_review"
        ).fetchone() == (2,)
        assert db.sql(
            "select count(*) from metric_coverage where metric='gross_profit' and reported=0"
        ).fetchone() == (8,)
        assert db.sql("select count(*) from financial_ratios where rd_percent=12").fetchone() == (
            4,
        )
        assert db.sql("select count(*) from products").fetchone() == (4,)
    with duckdb.connect(str(path.parent.parent / "research.duckdb"), read_only=True) as db:
        assert db.sql("select count(*) from latest_facts").fetchone() == (16,)


def test_missing_quarter_is_not_zero(workspace):
    old = build(workspace)
    path = workspace / "data/samples/engineering/quarters.csv"
    path.write_text("\n".join(r for r in path.read_text().splitlines() if "demo-NVDA-Q2" not in r))
    new = build(workspace)
    assert old.exists() and new != old
    with duckdb.connect(str(new), read_only=True) as db:
        assert db.sql("from derived_facts").fetchall() == []
        assert db.sql("from trailing_twelve_months where ticker='NVDA'").fetchall() == []


def test_cutoff_and_separation(workspace):
    ingest(workspace, date(2025, 4, 30))
    with duckdb.connect(str(build(workspace)), read_only=True) as db:
        assert db.sql("from benchmarks").fetchall() == []
        assert db.sql("select count(*) from customer_commitments").fetchone() == (1,)
    with pytest.raises(FileNotFoundError):
        build(workspace, demo=False)
