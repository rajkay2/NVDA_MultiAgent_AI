"""Offline checks for routing, local traces, diagnostics and bounded recovery."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from ollama import ResponseError

from nvda_ai.agents.financial_scope import LOOKUP, RATIO, VERIFY, ground
from nvda_ai.agents.reliable_selector import Selector, diagnose
from nvda_ai.orchestration.reliability_trials import dataset, score
from nvda_ai.orchestration.reliable_finance import evaluate, reliable_graph

ROOT = Path(__file__).resolve().parents[1]
ASOF = date(2025, 6, 1)
Q = "Arm R&D intensity Q1 FY2025"
JOB = ground(Q, ASOF)[0].jobs()[0]


def message(**updates):
    return AIMessage(content=json.dumps({"name": RATIO, "args": {**JOB.model_dump(), **updates}}))


@pytest.mark.parametrize(
    "patch,reason",
    [
        ({}, "OK"),
        ({"issuer": "NVDA"}, "ISSUER_MISMATCH"),
        ({"metric": "revenue"}, "METRIC_MISMATCH"),
        ({"period": "FY2024"}, "PERIOD_MISMATCH"),
        ({"issuer": "X"}, "INVALID_ISSUER"),
        ({"metric": "fabricated"}, "UNKNOWN_METRIC"),
        ({"sql": "secret"}, "EXTRA_ARGUMENT"),
        ({"issuer": 1}, "INVALID_TYPE"),
    ],
)
def test_diagnostics(patch, reason):
    assert diagnose(message(**patch), True, JOB, RATIO) == (RATIO, reason)


def test_native_and_structured_rejections():
    assert diagnose(AIMessage(content=""), False, JOB, RATIO)[1] == "NO_CALL"
    assert diagnose(AIMessage(content="invalid"), True, JOB, RATIO)[1] == "INVALID_JSON"
    assert diagnose(AIMessage(content="{}"), True, JOB, RATIO)[1] == "INVALID_ENVELOPE"
    call = {"name": LOOKUP, "args": JOB.model_dump(), "id": "1"}
    assert diagnose(AIMessage(content="", tool_calls=[call]), False, JOB, RATIO)[1] == "WRONG_TOOL"
    assert (
        diagnose(AIMessage(content="", tool_calls=[call, call]), False, JOB, RATIO)[1]
        == "MULTIPLE_CALLS"
    )


@pytest.mark.parametrize("case", dataset(ROOT)[30:], ids=lambda c: c["id"])
def test_holdout_scope(case):
    scope, _ = ground(case["question"], ASOF)
    if case["action"] == "clarify":
        assert scope is None
    else:
        assert [scope.tool(j) for j in scope.jobs()] + [VERIFY] == case["tools"]


def test_direct_path():
    selector = Selector(ROOT)
    selector.model = None
    c = dataset(ROOT)[3]
    r = evaluate(reliable_graph(ROOT, selector=selector), c["question"])
    row = score(c, r)
    assert row["passed"] and row["direct"] == 1 and row["model_tasks"] == row["correct_call"] == 0
    assert r["calls"] == [LOOKUP, VERIFY] and row["fallback"] == 0


def test_unassisted_repair_and_spans():
    selector = Selector(ROOT)
    selector.model = FakeMessagesListChatModel(responses=[message(period="FY2024"), message()])
    r = evaluate(reliable_graph(ROOT, selector=selector), Q)
    assert [a["repair"] for a in r["attempts"]] == ["initial", "unassisted"]
    assert r["outcome"]["fallback"] == 0
    assert [s["reason"] for s in r["trace"] if s["type"] == "llm"] == ["PERIOD_MISMATCH", "OK"]
    assert Q not in str(r["trace"])
    assert r["report"]["rows"][0]["value"] == 12


class Broken:
    def __init__(self, error):
        self.error = error

    def invoke(self, messages):
        raise self.error


@pytest.mark.parametrize(
    "error,code",
    [
        (httpx.ReadTimeout("private"), "TIMEOUT"),
        (ConnectionError("private"), "UNAVAILABLE"),
        (ResponseError("private", 503), "UNAVAILABLE"),
    ],
)
def test_bounded_failure(error, code):
    selector = Selector(ROOT)
    selector.model = Broken(error)
    r = evaluate(reliable_graph(ROOT, selector=selector), Q)
    assert [a["reason"] for a in r["attempts"]] == [code, code]
    assert r["outcome"]["transport_errors"] == 2
    assert r["outcome"]["fallback"] == 1 and r["calls"] == [RATIO, VERIFY]
    assert "private" not in str(r["attempts"])


def test_no_recovery_on_integrity_error():
    selector = Selector(ROOT)
    selector.model = Broken(ValueError("bad snapshot"))
    with pytest.raises(ValueError, match="bad snapshot"):
        evaluate(reliable_graph(ROOT, selector=selector), Q)


@pytest.mark.parametrize(
    "index,phrase", [(5, "series of 3"), (9, "QoQ"), (10, "YoY"), (17, "trailing twelve")]
)
def test_window_prompt_is_independent_of_original(index, phrase):
    selector = Selector(ROOT)
    c = dataset(ROOT)[index]
    scope, _ = ground(c["question"], ASOF)

    class Capture:
        def invoke(self, messages):
            text = messages[-1].content
            assert phrase in text and "excluded" not in text
            return AIMessage(content="{}")

    selector.model = Capture()
    result = selector.propose("excluded", scope, explicit_window=True)
    assert result["reason"] == "INVALID_ENVELOPE"


def test_permanent_model_failure_propagates():
    selector = Selector(ROOT)
    selector.model = Broken(ResponseError("missing", 404))
    with pytest.raises(ResponseError):
        evaluate(reliable_graph(ROOT, selector=selector), Q)


@pytest.mark.parametrize("explicit", [True, False])
def test_temporal_graph_variant(explicit):
    selector = Selector(ROOT)

    class Capture:
        def invoke(self, messages):
            text = messages[-1].content
            assert ("series of 3" in text) == explicit
            assert ("3 period(s)" in text) != explicit
            proposal = {
                "name": "get_financial_history",
                "args": {"issuer": "GOOGL", "metric": "revenue", "period": "Q1 FY2025"},
            }
            return AIMessage(content=json.dumps(proposal))

    selector.model = Capture()
    c = dataset(ROOT)[5]
    graph = reliable_graph(ROOT, selector=selector, explicit_windows=explicit)
    result = evaluate(graph, c["question"])
    assert score(c, result)["passed"] and result["outcome"]["fallback"] == 0


def test_compact_observation():
    captured = []

    class Capture:
        def invoke(self, messages):
            captured.extend(messages)
            task = json.loads(messages[-1].content.split("Current task: ")[1].splitlines()[0])
            return AIMessage(content=json.dumps({"name": RATIO, "args": task}))

    selector = Selector(ROOT)
    selector.model = Capture()
    r = evaluate(
        reliable_graph(ROOT, selector=selector), "Compare Arm and Google Q1 FY2025 R&D intensity"
    )
    assert r["outcome"]["claims"] == 2
    observations = [m.content for m in captured if m.type == "tool"]
    assert (
        len(observations) == 1 and "12.0000 %" in observations[0] and "http" not in observations[0]
    )
