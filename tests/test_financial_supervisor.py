"""Focused 03B tests. No inference server or external connections."""

import json
from datetime import date
from threading import Barrier

import pytest
from langchain_core.messages import AIMessage

from nvda_ai.orchestration.financial_supervisor import authorized, build_team, research

CUTOFF = date(2025, 6, 1)
Q = "Compare NVIDIA, AMD, Google and Arm Q1 FY2025 revenue"


class Router:
    def __init__(self, items):
        self.items = items

    def invoke(self, messages):
        return AIMessage(
            content=json.dumps({"assignments": [{"issuer": i, "clause": c} for i, c in self.items]})
        )


def answer(job):
    return {
        "report": {"rows": [{"issuer": job.issuer, "metric": "revenue"}], "status": "supported"}
    }


def test_fanout_and_failure_isolation(tmp_path):
    gate = Barrier(4, timeout=10)

    def work(job):
        gate.wait()
        if job.issuer == "AMD":
            raise TimeoutError("private error detail")
        return answer(job)

    names = ["NVDA", "AMD", "GOOGL", "ARM"]
    graph = build_team(
        tmp_path, supervisor=Router([(i, 1) for i in names]), workers=dict.fromkeys(names, work)
    )
    result, spans = research(graph, Q)
    assert result["routing"]["method"] == "model"
    assert result["status"] == "partial"
    assert result["findings"]["AMD"]["error"] == "TimeoutError"
    assert "private error detail" not in str(result)
    assert [r["issuer"] for r in result["rows"]] == ["NVDA", "GOOGL", "ARM"]
    assert sum(s["name"] == "collect" for s in spans) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Arm revenue",
        "What was Q1 FY2025 revenue?",
        "Compare NVIDIA and NVDA FY2024 revenue",
        "NVIDIA revenue and AMD gross margin Q1 FY2025",
        "NVIDIA FY2024 revenue; Arm gross margin",
        "Compare Google and XYZ FY2024 revenue",
    ],
)
def test_clarify_before_dispatch(tmp_path, text):
    graph = build_team(tmp_path, supervisor=object(), workers={})
    result, _ = research(graph, text)
    assert result["status"] == "clarify" and not result["rows"] and not result["findings"]


def test_scope_per_company():
    jobs, reason = authorized(
        "Compare NVIDIA, AMD, Google and Arm Q1 FY2025 revenue and R&D intensity", CUTOFF
    )
    assert not reason and len(jobs) == 4
    assert all(j.scope.issuers == (i,) and len(j.scope.jobs()) == 2 for i, j in jobs.items())
    jobs, reason = authorized("Arm FY2024 revenue; NVIDIA Q1 FY2025 R&D intensity", CUTOFF)
    assert (
        not reason
        and jobs["ARM"].scope.period == "FY2024"
        and jobs["NVDA"].scope.metrics == ("rd_intensity",)
    )


@pytest.mark.parametrize(
    "items", [[("AMD", 1)], [("ARM", 1), ("ARM", 1)], [("ARM", 2), ("NVDA", 1)]]
)
def test_no_unauthorized_delegation(tmp_path, items):
    graph = build_team(tmp_path, supervisor=Router(items), workers={"ARM": answer, "NVDA": answer})
    r, _ = research(graph, "Arm FY2024 revenue; NVIDIA Q1 FY2025 revenue")
    assert r["routing"]["method"] == "grounded fallback"
    assert set(r["findings"]) == {"ARM", "NVDA"}
    assert r["status"] == "supported"


def test_wrong_issuer_is_quarantined(tmp_path):
    def wrong(job):
        result = answer(job)
        result["report"]["rows"][0]["issuer"] = "AMD"
        return result

    team = build_team(tmp_path, supervisor=Router([("ARM", 1)]), workers={"ARM": wrong})
    r, _ = research(team, "Arm FY2024 revenue")
    assert r["status"] == "failed" and not r["rows"]
