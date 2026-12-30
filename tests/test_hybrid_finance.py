"""These graph tests use no model server or network."""

from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from nvda_ai.agents.financial_scope import LOOKUP, VERIFY, Inputs, Scope, ground
from nvda_ai.orchestration.financial_benchmark import cases, grade
from nvda_ai.orchestration.hybrid_finance import build, matches, run
from nvda_ai.tools.native.finance import tools_for

ROOT = Path(__file__).resolve().parents[1]
ASOF = date(2025, 6, 1)


@pytest.mark.parametrize("case", cases(ROOT), ids=lambda c: c["id"])
def test_grounding(case):
    scope, _ = ground(case["question"], ASOF)
    if not scope:
        assert case["action"] == "clarify"
    else:
        assert scope.action == case["action"]
        assert [scope.tool(job) for job in scope.jobs()] + [VERIFY] == case["tools"]


@pytest.mark.parametrize(
    "question",
    [
        "Arm and ARM Q1 FY2025 revenue",
        "AMD revenue and sales FY2024",
        "NVIDIA revenue Q1 FY2024 Q2 FY2025",
        "NVIDIA revenue growth FY2024",
        "Compare Google Q1 FY2025 revenue",
        "Google Q1 FY2025 revenue and profit per share",
        "NVIDIA TTM inventory Q1 FY2025",
        "NVIDIA Q1 FY2025 revenue plus unknown forecasts",
        "Compare Arm and FakeCorp FY2024 revenue",
        "NVIDIA Q0 FY2024 revenue",
    ],
)
def test_fail_closed(question):
    assert ground(question, ASOF)[0] is None


def test_validation():
    with pytest.raises(ValidationError):
        Scope(issuers=("NVDA",), metrics=("revenue",), period="FY2024", action="compare")
    with pytest.raises(ValidationError):
        Inputs(issuer="ARM", metric="revenue", period="2024", sql="SELECT 1")
    scope, _ = ground("NVIDIA Q1 FY2025 revenue", ASOF)
    job = scope.jobs()[0]
    for patch in [
        {"issuer": "AMD"},
        {"period": "FY2024"},
        {"metric": "gross_margin"},
        {"sql": "bad"},
    ]:
        assert not matches({"name": LOOKUP, "args": {**job.model_dump(), **patch}}, scope, job)


class Wrong:
    def __init__(self):
        self.history = []

    def invoke(self, messages):
        self.history.append(messages)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": LOOKUP,
                    "id": "invented",
                    "args": {"issuer": "AMD", "metric": "revenue", "period": "FY2020"},
                }
            ],
        )


def test_fallback_and_loop():
    model = Wrong()
    result = run(build(ROOT, model=model), "Compare NVIDIA and Google Q1 FY2025 revenue")
    assert result["calls"] == [LOOKUP, LOOKUP, VERIFY]
    assert result["outcome"]["fallback"] == 2 and result["outcome"]["retries"] == 1
    assert any(isinstance(m, ToolMessage) for m in model.history[-1])
    assert [x["value"] for x in result["report"]["rows"]] == [25, 50]
    assert result["trace"][0]["claims"] == 2
    assert grade(cases(ROOT)[22], result)["passed"]
    result["report"]["rows"][0]["value"] = 0
    assert not grade(cases(ROOT)[22], result)["passed"]


def test_no_model_on_ambiguity():
    model = Wrong()
    g = build(ROOT, model=model)
    for c in cases(ROOT)[24:26]:
        r = run(g, c["question"])
        assert grade(c, r)["passed"] and not r["calls"] and not model.history


def test_tool_surface():
    tools = tools_for(ROOT)
    assert len({t.name for t in tools}) == 6
    for t in tools:
        assert set(t.tool_call_schema.model_fields) == (
            set() if t.name == VERIFY else {"issuer", "metric", "period"}
        )
