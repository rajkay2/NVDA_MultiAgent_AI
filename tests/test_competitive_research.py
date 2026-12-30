import json
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from nvda_ai.orchestration.competitive_research import PRODUCTS, QUESTIONS, investigate, route
from nvda_ai.orchestration.financial_supervisor import authorized
from nvda_ai.orchestration.financial_system import run_system
from nvda_ai.orchestration.public_finance import (
    AS_OF,
    build_public,
    connect,
    read_report,
    verify_periods,
)

ROOT = Path(__file__).resolve().parents[1]


class Model:
    def __init__(self, response):
        self.response = response

    def invoke(self, messages):
        if isinstance(self.response, Exception):
            raise self.response
        return AIMessage(content=json.dumps(self.response))


def test_ten_routes():
    context = {
        k: {"url": "https://example.test", "edition": "2025-01-01", "chunk": "abc", "passage": v}
        for k, v in PRODUCTS.items()
    }
    s, trace = investigate(
        ROOT,
        context=context,
        planner=Model({"routes": list(reversed(QUESTIONS)), "cross_check": "growth"}),
    )
    assert list(s["results"]) == list(reversed(QUESTIONS))
    assert s["diagnostic"]["reason"] == "accepted"
    assert len({x["trace_id"] for x in trace}) == 1
    assert sum(x["name"] == "financial_evidence" for x in trace) == 4
    assert "66.90%" in s["results"]["growth"]["answer"]
    assert "49.72" in s["results"]["margin"]["answer"]
    assert "56.42%" in s["results"]["innovation"]["answer"]
    assert "74.07%" in s["results"]["cloud"]["answer"]
    assert "74.50" in s["results"]["datacenter"]["answer"]
    assert "20.53%" in s["results"]["royalties"]["answer"]
    assert "44.77%" in s["results"]["cash"]["answer"]
    assert "96.68" in s["results"]["pricing"]["answer"]
    assert "MI350" in s["results"]["threat"]["answer"]
    assert s["results"]["gaps"]["status"] == "insufficient"
    for item in s["results"].values():
        assert item["sources"]
        assert all(date.fromisoformat(r[3]) <= AS_OF for r in item["sources"])


def test_only_needed_agent():
    s, _ = investigate(ROOT, QUESTIONS["cloud"], context={}, planner=Model(TimeoutError()))
    assert list(s["evidence"]) == ["GOOGL"]
    assert s["diagnostic"]["reason"] == "transport"
    assert "74.07%" in s["results"]["cloud"]["answer"]


def test_wrong_route():
    d = route([QUESTIONS["growth"]], Model({"routes": ["cash"], "cross_check": "growth"}))
    assert d["plan"] == ["growth"]
    assert d["diagnostic"]["reason"] == "missing_or_unauthorized_route"
    assert d["diagnostic"]["proposed"]["routes"] == ["cash"]
    assert "cash" in d["diagnostic"]["output"]


def test_missing_passage():
    s, _ = investigate(ROOT, QUESTIONS["threat"], planner=Model({}), context={})
    assert s["diagnostic"]["reason"] == "schema"
    assert s["results"]["threat"]["status"] == "withheld"


def test_skip_planner():
    graph = build_public(
        ROOT,
        grounded_router=True,
        context={},
        planner=Model(AssertionError()),
        writer=Model({"sentences": ["E1 company"]}),
    )
    s, _ = run_system(graph, "NVIDIA FY2026 revenue", AS_OF)
    assert s["planning"] == "direct lookup" and not s["planner_diagnostic"]["attempted"]
    assert s["review"]["checked"] == 1


@pytest.mark.parametrize(
    "alteration",
    [
        "update quarters set q=1 where issuer='AMD' and q=2",
        "update sources set published='2027-01-01'",
        "update profit set operating_income=0 where issuer='ARM'",
        "delete from sources where source_type='20-F'",
    ],
)
def test_bad_evidence(alteration):
    with connect(ROOT) as db:
        db.execute(alteration)
        with pytest.raises(ValueError):
            verify_periods(db)


def test_trailing_profit():
    jobs, _ = authorized("NVIDIA TTM Q1 FY2027 operating income", AS_OF)
    report, _ = read_report(ROOT, jobs["NVDA"])
    assert report["rows"][0]["value"] == 162285000000
    assert all(c["period_end"] < c["filed"] <= AS_OF for c in report["rows"][0]["citations"])
