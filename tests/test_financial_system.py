"""No Ollama or hosted services needed. Use the real local research and validation graphs."""

import json
from decimal import Decimal
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from nvda_ai.orchestration.financial_supervisor import build_team
from nvda_ai.orchestration.financial_system import build_system, relative_changes, run_system

ROOT = Path(__file__).resolve().parents[1]
Q = "Compare NVIDIA and Google Q1 FY2025 revenue"
TASK = {"clause": 1, "metric": "revenue", "issuers": ["NVDA", "GOOGL"], "operation": "difference"}
OK = {"sentences": ["D1 higher", "E1 company", "E2 period"]}
BAD = {"sentences": ["D1 lower", "E1 company", "E2 period"]}


class Replies:
    def __init__(self, *items):
        self.items = iter(items)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(json.loads(messages[-1].content.removesuffix(" /no_think")))
        return AIMessage(content=json.dumps(next(self.items)))


def graph(writer, planner=None, team=None):
    return build_system(
        ROOT,
        team=team or build_team(ROOT, grounded_router=True),
        planner=planner or Replies({"tasks": [TASK]}),
        writer=writer,
    )


def test_full_graph():
    state, trace = run_system(graph(Replies(OK)), Q)
    assert state["review"]["status"] == "approved"
    assert state["planning"] == "qwen3:4b"
    assert state["relative"][0]["percent"] == 100
    assert "+100.00%" in state["report"]
    assert len({s["trace_id"] for s in trace}) == 1
    assert {
        "research",
        "supervisor",
        "NVDA",
        "GOOGL",
        "collect",
        "planner",
        "executor",
        "writer",
        "validator",
        "approve",
        "get_financial_metric",
        "verify_financial_evidence",
    } <= {s["name"] for s in trace}
    assert trace[0]["paid_api_usd"] == 0


def test_bad_plan_and_one_correction():
    writer = Replies(BAD, OK)
    s, t = run_system(graph(writer, Replies({"tasks": [{**TASK, "issuers": ["ARM"]}]})), Q)
    assert s["planning"] == "grounded fallback"
    assert s["verdict"] == "approve" and s["attempts"] == 2
    assert writer.calls[-1]["feedback"]
    assert sum(x["name"] == "correction" for x in t) == 1


@pytest.mark.parametrize(
    "bad",
    [
        BAD,
        {"sentences": ["E1 period"]},
        {"sentences": ["E1 company", "E1 company"]},
        {"sentences": ["E1 company", "invented 99 USD"]},
    ],
)
def test_bounded_rejection(bad):
    s, t = run_system(graph(Replies(bad, bad)), Q)
    assert s["verdict"] == "reject" and s["attempts"] == 2
    assert "USD" not in s["report"] and "99" not in s["report"]
    assert sum(x["name"] == "writer" for x in t) == 2


@pytest.mark.parametrize(
    ("q", "status"), [("Arm revenue", "clarify"), ("AMD Q1 FY2025 revenue", "withheld")]
)
def test_skip_writer(q, status):
    s, t = run_system(graph(Replies()), q)
    assert s["review"]["status"] == status and s["attempts"] == 0
    assert not any(x["name"] == "writer" for x in t)


def test_partial():
    s, _ = run_system(
        graph(Replies({"sentences": ["E1 company", "E2 period", "E3 company"]})),
        "Compare NVIDIA, AMD, Google and Arm Q1 FY2025 revenue",
    )
    assert s["verdict"] == "partial" and "conflict" in s["report"]
    assert not s["relative"] and "Comparison withheld" in s["report"]


def test_evidence_failure_does_not_retry(monkeypatch):
    def failed(*args):
        raise ValueError("private detail")

    monkeypatch.setattr("nvda_ai.orchestration.financial_system.validate", failed)
    s, t = run_system(graph(Replies(OK)), Q)
    assert s["review"]["status"] == "blocked" and s["attempts"] == 1
    assert "private" not in s["report"] and not any(x["name"] == "correction" for x in t)


@pytest.mark.parametrize(
    ("base", "delta", "unit", "expected"),
    [
        (3, 1, "USD", Decimal("33.33")),
        (50, -25, "USD", -50),
        (0, 10, "USD", None),
        (-1, 1, "USD", None),
        (50, 5, "percentage points", "skip"),
    ],
)
def test_relative_policy(base, delta, unit, expected):
    got = relative_changes(
        {
            "claims": {"E1": {"value": Decimal(base)}},
            "differences": [{"left": "E2", "right": "E1", "value": Decimal(delta), "unit": unit}],
        }
    )
    if expected == "skip":
        assert got == []
    else:
        assert got[0]["percent"] == expected


def test_modified_percentage_is_blocked(monkeypatch):
    def changed(draft):
        return [{"left": "E2", "right": "E1", "percent": Decimal("999.00")}]

    monkeypatch.setattr("nvda_ai.orchestration.financial_system.relative_changes", changed)
    state, _ = run_system(graph(Replies(OK)), Q)
    assert state["verdict"] == "reject" and state["attempts"] == 1
    assert "999" not in state["report"]


def test_single_company():
    lookup = {**TASK, "issuers": ["NVDA"], "operation": "lookup"}
    system = graph(Replies({"sentences": ["E1 company"]}), Replies({"tasks": [lookup]}))
    state, _ = run_system(system, "NVIDIA Q1 FY2025 revenue")
    assert state["verdict"] == "approve"
    assert not state["relative"] and not state["draft"]["differences"]


def test_partial_writer_menu_excludes_unavailable_comparisons():
    writer = Replies({"sentences": ["E1 company", "E2 period", "E3 company"]})
    state, _ = run_system(graph(writer), "Compare NVIDIA, AMD, Google and Arm Q1 FY2025 revenue")
    assert state["verdict"] == "partial"
    prompt = writer.calls[0]
    assert prompt["required_ids"] == ["E1", "E2", "E3"]
    assert not any(k.startswith("D") for k in prompt["menu"])
    assert all(k in prompt["menu"] for k in prompt["valid_format"]["sentences"])
