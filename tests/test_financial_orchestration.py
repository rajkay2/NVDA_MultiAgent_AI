from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from threading import Barrier
from time import sleep

import pytest

from nvda_ai.agents.specialists import financial
from nvda_ai.agents.specialists.financial import Finding
from nvda_ai.orchestration.financial_team import analyze, build_team, merge
from nvda_ai.rag.retrieval.temporal_benchmark import check, extension
from nvda_ai.rag.retrieval.temporal_math import compute, replay, review
from nvda_ai.rag.retrieval.temporal_reconciliation import ledger, reconcile

ROOT = Path(__file__).resolve().parents[1]
ASOF = date(2025, 6, 1)


def test_parallel_collect():
    barrier = Barrier(4, timeout=10)

    def worker(root, job):
        barrier.wait()
        return Finding(issuer=job.issuer, status="insufficient", claims=[], gaps=[], limitations=[])

    r, t = analyze(
        build_team(ROOT, worker), "Compare AMD, ARM, NVIDIA and Google Q1 FY2025 revenue", ASOF
    )
    assert len(r["issuer_status"]) == 4
    names = [x["name"] for x in t]
    assert names.count("specialist") == 4 and names.count("planner") == 1
    assert names.index("planner") < names.index("executor") < names.index("validator")
    with pytest.raises(ValueError, match="Duplicate"):
        merge({"AMD": 1}, {"AMD": 2})


def test_filing_search_is_single_writer(monkeypatch):
    active = []
    start = Barrier(2, timeout=10)

    class FakeLibrary:
        def __init__(self, root):
            self.before = []

        def search(self, plan, corpus):
            active.append(plan)
            sleep(0.03)
            assert active == [plan]
            active.pop()
            self.before.append(plan)
            return plan

    def run(issuer):
        library = financial.FilingSearch(ROOT)
        start.wait()
        assert library.search(issuer, "demo") == issuer
        return library.before

    monkeypatch.setattr(financial, "CommercialSearch", FakeLibrary)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run, ["AMD", "NVDA"])) == [["AMD"], ["NVDA"]]


def test_real_tool_isolation():
    team = build_team(ROOT)
    q = "Compare NVIDIA and AMD Q1 FY2025 revenue"
    r, t = analyze(team, q, ASOF)
    assert r["status"] == "partial" and r["issuer_status"]["AMD"] == "conflict"
    assert [x["issuer"] for x in r["rows"]] == ["NVDA"] and not r["comparisons"]
    assert {x["issuer"] for x in t if x["type"] == "tool"} == {"NVDA", "AMD"}
    assert len({x["trace_id"] for x in t}) == 1 and q not in str(t)
    assert analyze(team, q, ASOF, parallel=False)[0]["summary"] == r["summary"]


def test_no_issuer():
    assert analyze(build_team(ROOT), "revenue?", ASOF)[0]["status"] == "clarify"


@pytest.mark.parametrize(
    "case", [c for c in extension(ROOT) if c["corpus"] != "demo"], ids=lambda c: c["id"]
)
def test_extension(case):
    assert check(ROOT, case, None)[0]["passed"]


def test_strict_mirror_and_cutoff():
    q = "How many MI450 GPUs did OCI receive from AMD?"
    sources = [s for s in ledger(ROOT) if s[0].publisher != "auditor"]
    assert reconcile(ROOT, q, ASOF, sources, "strict")["status"] == "insufficient"
    assert not review(ROOT, q, date(2024, 12, 31))["events"]
    assert review(ROOT, q, ASOF)["events"][0]["value"] == 400


def test_lineage_and_unit_guards():
    q = "Calculate implied unit price IBM paid for X900 GPUs received under contract Z1"
    r = review(ROOT, q, ASOF)
    r["calculation"]["inputs"][0]["sources"] = ["unrelated"]
    assert not replay(ROOT, q, ASOF, "enhanced", r["calculation"])
    r["events"][0]["contract"] = "Z9"
    assert compute("divide", r["events"]) is None
    assert (
        compute(
            "sum", review(ROOT, "How many H200 GPUs did Google have in service?", ASOF)["events"]
        )
        is None
    )


def test_dispute_is_local():
    sources = list(ledger(ROOT))
    hit, body, demo = next(s for s in sources if s[0].id == "errata")
    from types import SimpleNamespace

    third = SimpleNamespace(**{**vars(hit), "id": "third"})
    result = reconcile(
        ROOT,
        "How many B200 GPUs did Meta receive?",
        ASOF,
        [*sources, (third, body.replace("D1", "D2"), demo)],
        "enhanced",
    )
    assert result["status"] == "partial" and [e["contract"] for e in result["events"]] == ["D2"]
    assert result["conflicts"][0]["contract"] == "D1"
