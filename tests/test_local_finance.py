"""Network-free tests for the local model comparison."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from nvda_ai.models import local_finance as lab

ROOT = Path(__file__).resolve().parents[1]


def test_cases():
    cases = lab.cases(ROOT)
    assert len({k for k, _, _ in cases}) == len(cases) == 8
    for _, _, label in cases:
        assert lab.score(AIMessage(content=label.model_dump_json()), label)["exact"]


@pytest.mark.parametrize("name", ["qwen3:4b-cloud", "qwen3:8b:cloud", "unknown"])
def test_allowlist(name):
    with pytest.raises(ValueError, match="approved"):
        lab.chat(name)


def test_schema_does_not_ensure_correctness():
    expected = lab.cases(ROOT)[0][2]
    wrong = expected.model_copy(update={"issuers": ["AMD"]})
    scored = lab.score(AIMessage(content=wrong.model_dump_json()), expected)
    assert scored["schema_ok"] and not scored["exact"] and not scored["issuers"]
    assert not lab.score(AIMessage(content="bad JSON"), expected)["schema_ok"]


def test_local_only():
    model = lab.chat("qwen3:4b")
    assert model.base_url == "http://127.0.0.1:11434"
    assert not model.client_kwargs["trust_env"] and not model.client_kwargs["follow_redirects"]
    assert model.num_gpu == 0 and model.reasoning is False


def test_missing_model(monkeypatch):
    monkeypatch.setattr(lab, "runtime", lambda path: {"models": []})
    with pytest.raises(RuntimeError, match="Pull"):
        lab.run_model("qwen3:8b", [])


def test_unload_on_failure(monkeypatch):
    calls = []

    def fake(path, payload=None):
        calls.append((path, payload))
        return {"models": [{"name": "qwen3:4b"}]}

    def fail(*args):
        raise TimeoutError

    monkeypatch.setattr(lab, "runtime", fake)
    monkeypatch.setattr(lab, "infer", fail)
    with pytest.raises(TimeoutError):
        lab.run_model("qwen3:4b", [])
    assert calls[-1][0] == "/api/generate" and calls[-1][1]["keep_alive"] == 0
