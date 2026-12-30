"""Offline end-to-end checks for the 03C release boundary."""

from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest

from nvda_ai.orchestration.financial_report import aligned, synthesize, validate
from nvda_ai.orchestration.financial_supervisor import build_team, research

ROOT = Path(__file__).resolve().parents[1]
PAIR = "Compare NVIDIA and Google Q1 FY2025 revenue"


@pytest.fixture(scope="module")
def team():
    return build_team(ROOT, grounded_router=True)


@pytest.fixture(scope="module")
def pair(team):
    return research(team, PAIR)[0]


def test_report_and_local_spans(pair):
    state, spans = synthesize(ROOT, PAIR, pair)
    assert state["review"]["status"] == "approved"
    assert state["review"]["checked"] == 2
    assert "GOOGL [E2] minus NVDA [E1] = 25.0000 USD" in state["report"]
    assert "qualified" in state["report"] and "companyfacts.json" in state["report"]
    assert [
        s["name"] for s in spans if s["name"] in {"planner", "executor", "validator", "release"}
    ] == ["planner", "executor", "validator", "release"]


def test_conflict_isolated(team):
    q = "Compare NVIDIA, AMD, Google and Arm Q1 FY2025 revenue"
    state, _ = synthesize(ROOT, q, research(team, q)[0])
    assert state["review"]["status"] == "partial"
    assert state["review"]["checked"] == 3
    assert "AMD Q1 FY2025 revenue — conflict" in state["report"]
    assert "Comparison withheld" in state["report"] and not state["draft"]["differences"]


@pytest.mark.parametrize(
    ("q", "status"), [("Arm revenue", "clarify"), ("AMD Q1 FY2025 revenue", "withheld")]
)
def test_no_claims(team, q, status):
    state, _ = synthesize(ROOT, q, research(team, q)[0])
    assert state["review"]["status"] == status
    assert "[E1]" not in state["report"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("unit", "EUR"),
        ("citations", []),
        ("artifact", "fake.json"),
        ("value", 9999),
        ("decision", "eligible"),
    ],
)
def test_tampering_is_blocked(pair, field, value):
    p = deepcopy(pair)
    p["findings"]["NVDA"]["report"]["rows"][0][field] = value
    state, _ = synthesize(ROOT, PAIR, p)
    assert state["review"]["status"] == "blocked"
    assert "[E1]" not in state["report"] and "9999" not in state["report"]


def test_reject_wrong_cutoff(pair):
    state, _ = synthesize(ROOT, PAIR, pair, date(2025, 1, 1))
    assert state["review"]["status"] == "blocked"


def test_reject_wrong_arithmetic(pair):
    state, _ = synthesize(ROOT, PAIR, pair)
    state["draft"]["differences"][0]["value"] += 1
    with pytest.raises(ValueError, match="Draft"):
        validate(ROOT, state)


@pytest.mark.parametrize("key", ["start", "end", "basis", "unit", "snapshot", "scope"])
def test_incompatible_comparisons(pair, key):
    a, b = pair["rows"]
    assert not aligned([a, {**b, key: "different"}])


def test_separate_clauses(team):
    q = "NVIDIA Q1 FY2025 revenue; Google Q1 FY2025 revenue"
    state, _ = synthesize(ROOT, q, research(team, q)[0])
    assert state["review"]["checked"] == 2
    assert not state["draft"]["differences"]
