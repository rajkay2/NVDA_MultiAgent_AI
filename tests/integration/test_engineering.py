"""Synthetic acceptance checks for 01B."""

import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pytest

from nvda_ai.rag.ingestion.engineering import build
from nvda_ai.rag.ingestion.fiscal import calendar_rows
from nvda_ai.rag.ingestion.pipeline import ingest

ROOT = Path(__file__).resolve().parents[2]


def test_53_week_calendar_and_open_year():
    # A 53-week fiscal year must not shift the projected start back a week.
    rows = list(
        calendar_rows("Example", [(date(2023, 1, 1), date(2024, 1, 6))], [], date(2024, 5, 1), 3)
    )
    assert any(row[4:] == (4, date(2023, 10, 1), date(2024, 1, 6), "annual") for row in rows)
    assert any(row[4:] == (1, date(2024, 1, 7), date(2024, 4, 6), "projected") for row in rows)
    assert not list(calendar_rows("Unknown", [], [], date(2024, 5, 1), 3))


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
        assert db.sql(
            "select difference from reconciliation where ticker='AMD' and metric='revenue'"
        ).fetchone() == (-1,)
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


@pytest.fixture
def lab(workspace):
    # Tests mutate a disposable archive, never the upstream snapshot.
    with duckdb.connect(str(build(workspace))) as db:
        yield db


def test_statuses_and_expected_slots(lab):
    assert dict(
        lab.sql("select ticker,status from reconciliation where metric='revenue'").fetchall()
    ) == {"NVDA": "DERIVED", "ARM": "INCOMPLETE", "GOOGL": "VERIFIED", "AMD": "CONFLICT"}
    assert lab.sql("""select fiscal_q, calendar_source from reported_quarters
        where period_end='2025-03-31' and ticker='NVDA' and metric='revenue'""").fetchone() == (
        1,
        "projected",
    )
    assert lab.sql("""select distinct status from quarterly_financials
        where period_end='2025-03-31'""").fetchall() == [("REPORTED",)]
    lab.execute("delete from latest_facts where accession='demo-NVDA-Q2'")
    assert lab.sql("""select status from reconciliation
        where ticker='NVDA' and metric='revenue'""").fetchone() == ("INCOMPLETE",)
    assert lab.sql("""select expected_end from missing_periods
       where ticker='NVDA' and metric='revenue' and fiscal_label='FY2024'
       and kind='quarter' order by 1""").fetchall() == [(date(2024, 6, 30),), (date(2024, 12, 31),)]


def test_changed_tag_and_approved_mapping(lab):
    lab.execute("update latest_facts set tag='SalesRevenueNet' where accession='demo-AMD-Q2'")
    assert lab.sql("""select status from reconciliation where metric='revenue'
        and ticker='AMD'""").fetchone() == ("UNVERIFIED",)
    assert lab.sql("""select distinct status,needs_review,amount from trailing_twelve_months
        where ticker='AMD'""").fetchall() == [("UNVERIFIED", True, None)]
    lab.execute("update tag_map set accounting_basis='Revenues' where tag='SalesRevenueNet'")
    assert lab.sql("""select distinct status from trailing_twelve_months where ticker='AMD'
        """).fetchall() == [("CONFLICT",)]
    # Even if each fiscal year checks out, the next year's tag may be incompatible.
    lab.execute("""update latest_facts set tag='SalesRevenueNet' where ticker='GOOGL'
                   and period_end='2025-03-31' and metric='revenue'""")
    lab.execute("update tag_map set accounting_basis=tag")
    assert lab.sql("""select status from trailing_twelve_months where ticker='GOOGL'
        order by period_end""").fetchall() == [("VERIFIED",), ("UNVERIFIED",)]


def test_late_annual_and_late_quarter(lab):
    lab.execute("update latest_facts set filed='2025-05-30' where ticker='AMD' and kind='annual'")
    assert lab.sql("""select available_on,validation_available_on from trailing_twelve_months
        where ticker='AMD' order by period_end""").fetchall() == [
        (date(2025, 2, 15), date(2025, 5, 30)),
        (date(2025, 5, 15), date(2025, 5, 30)),
    ]
    lab.execute("update latest_facts set filed='2025-05-29' where accession='demo-GOOGL-Q4'")
    assert lab.sql("""select validation_available_on from reconciliation where ticker='GOOGL'
        and metric='revenue'""").fetchone() == (date(2025, 5, 29),)


def test_rounding_thresholds(lab):
    for absolute, relative, status in [
        (0.99, 0, "CONFLICT"),
        (1, 0, "VERIFIED"),
        (0, 0.004, "VERIFIED"),
    ]:
        lab.execute("update tolerances set absolute_usd=?,relative=?", [absolute, relative])
        assert lab.sql("""select status,difference from reconciliation
            where ticker='AMD' and metric='revenue'""").fetchone() == (status, -1)


def test_ratio_quality(lab):
    assert lab.sql("""select rd_status,rd_percent,rd_needs_review from financial_ratios
        where ticker='AMD' and period_end='2024-12-31'""").fetchone() == ("CONFLICT", None, True)
    lab.execute("""update latest_facts set tag='Unknown' where ticker='NVDA'
        and metric='research_and_development' and kind='quarter'""")
    assert lab.sql("""select rd_status,rd_percent,gross_margin_status from financial_ratios
        where ticker='NVDA' and period_end='2025-03-31'""").fetchone() == (
        "UNVERIFIED",
        None,
        "INCOMPLETE",
    )
    lab.execute("""update latest_facts set amount=0 where ticker='ARM'
        and metric='revenue' and kind='quarter'""")
    assert lab.sql("""select rd_status,rd_percent from financial_ratios
        where ticker='ARM'""").fetchone() == ("UNVERIFIED", None)


def test_reference_schedule(workspace):
    folder = workspace / "data/samples/engineering"
    (folder / "fiscal_calendar.csv").write_text(
        "ticker,fy_start,q1_end,q2_end,q3_end,q4_end,fiscal_label,published\n"
        "NVDA,2025-01-01,2025-03-31,2025-06-30,2025-09-30,2025-12-31,Example25,2025-01-15\n"
        "AMD,2025-01-01,2025-03-31,2025-06-30,2025-09-30,2025-12-31,Future25,2025-07-01\n"
    )
    with duckdb.connect(str(build(workspace)), read_only=True) as db:
        assert (
            db.sql("""select distinct ticker,fiscal_label,calendar_source from reported_quarters
            where period_end='2025-03-31' and ticker in ('NVDA','AMD') order by ticker""").fetchall()
            == [("AMD", "FY2025", "projected"), ("NVDA", "Example25", "reference")]
        )
