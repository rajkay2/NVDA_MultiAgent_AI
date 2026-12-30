"""Pinned public figures. No network or inference required."""

import json
from datetime import date
from pathlib import Path
from shutil import copytree

import pytest
from langchain_core.messages import AIMessage

from nvda_ai.orchestration.financial_supervisor import authorized
from nvda_ai.orchestration.financial_system import run_system
from nvda_ai.orchestration.public_finance import AS_OF, build_public, connect, read_report

ROOT = Path(__file__).resolve().parents[1]


class Reply:
    def __init__(self, data):
        self.data = data

    def invoke(self, messages):
        return AIMessage(content=json.dumps(self.data))


def test_annual():
    with connect(ROOT) as db:
        assert db.sql("select count(*) from fiscal").fetchone() == (20,)
        assert db.sql("select count(*) from reconciliation where delta=0").fetchone() == (12,)
        assert db.sql(
            "select gross_profit from fiscal where issuer='GOOGL' and fy=2025"
        ).fetchone() == (240301,)
        assert db.sql(
            "select free_cash_flow from fiscal where issuer='AMD' and fy=2025"
        ).fetchone() == (5519,)
        assert db.sql(
            "select count(*) from fiscal where royalties+licensing=revenue"
        ).fetchone() == (2,)


def test_window():
    with connect(ROOT) as db:
        assert dict(db.sql("select issuer,ttm from common_window").fetchall()) == {
            "NVDA": 253491,
            "AMD": 37454,
            "GOOGL": 422498,
            "ARM": 4920,
        }
        assert db.sql("select max(offset_days) from common_window").fetchone() == (26,)
        assert db.sql("select count(*) from rolling where ttm is null").fetchone() == (12,)


def test_invalid_source(tmp_path):
    folder = tmp_path / "data/public04"
    copytree(ROOT / "data/public04", folder)
    path = folder / "annual.csv"
    path.write_text(path.read_text().replace("215938", "215939"))
    with pytest.raises(ValueError, match="Changed"):
        connect(tmp_path)


def test_cutoff():
    jobs, _ = authorized("NVIDIA FY2026 revenue", date(2025, 1, 1))
    with pytest.raises(ValueError, match="June"):
        read_report(ROOT, jobs["NVDA"])


def test_ttm():
    jobs, _ = authorized("NVIDIA TTM Q1 FY2027 revenue", AS_OF)
    r, _ = read_report(ROOT, jobs["NVDA"])
    assert r["rows"][0]["value"] == 253491000000
    assert len(r["rows"][0]["citations"]) == 4


def test_graph():
    system = build_public(
        ROOT,
        grounded_router=True,
        context={},
        planner=Reply({}),
        writer=Reply({"sentences": ["E1 company", "E2 company"]}),
    )
    state, trace = run_system(system, "Compare AMD and Google FY2025 revenue", AS_OF)
    assert state["package"]["mode"] == "PUBLIC04"
    assert state["verdict"] == "partial" and "Comparison withheld" in state["report"]
    assert "DEMO" not in state["report"] and "sec.gov" in state["report"]
    assert sum(s["name"] == "read_public_financials" for s in trace) == 2


def test_missing_coverage():
    jobs, _ = authorized("AMD FY2018 revenue", AS_OF)
    r, _ = read_report(ROOT, jobs["AMD"])
    assert r == {"status": "insufficient", "rows": []}
