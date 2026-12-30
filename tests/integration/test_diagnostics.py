"""Contracts for 02B.1 without network or downloaded models."""

from pathlib import Path

import pytest

from nvda_ai.rag.retrieval import diagnostics as d
from nvda_ai.rag.retrieval.hybrid import fuse


def test_review_is_isolated(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    original = d.read_labels(root)
    rows = {f"{t}{i}": {} for t in original["fingerprints"] for i in range(30)}
    monkeypatch.setattr(d, "validate_labels", lambda data, rows: None)
    qs, spec = d.reviewed(root, rows)
    assert len(qs) == 21 and len(spec["bundles"]) == 5
    assert sum(bool(q["answer"]) for q in qs) == 17
    assert qs[0]["grades"]["AMD1"] == 3 and qs[0]["grades"]["AMD4"] == 2
    assert qs[-1]["grades"]["AMD4"] == 3
    assert qs[9]["grades"]["GOOGL2"] == qs[18]["grades"]["OCI9"] == 3
    assert original == d.read_labels(root) and original["questions"][0]["grades"]["AMD1"] == 2


def test_query_filter_and_fusion():
    assert d.clean("Which software for the MI350 and ROCm 7?") == ["software", "mi350", "rocm", "7"]
    lists = [["a", "a", "b"], ["b", "a"], ["a"]]
    assert d.weighted(lists, [1] * 3) == fuse(*lists)
    assert d.weighted(lists, [0.2, 0.6, 0.2])["b"] == pytest.approx(0.2 / 62 + 0.6 / 61)
    with pytest.raises(ValueError):
        d.weighted(lists, [1])


def test_reserved_slots_even_outside_pool():
    assert d.protect(list("abcdef"), list("bgbhi")) == list("abcgh")
    assert d.protect(list("abcdef"), []) == list("abcde")
    assert d.protect([], ["x"]) == ["x"]


def test_direct_and_compound():
    grades = {"a": 2, "b": 3}
    assert d.direct_rr(["a", "b"], grades) == 0.5
    assert d.direct_rr(list("acdefb"), grades) == 0
    assert d.direct_rr(["a"], {"a": 1}) is None
    facets = {"stack": ["a"], "version": ["b", "c"]}
    assert d.coverage(list("ac"), facets)["complete"]
    assert d.coverage(list("bbcd"), facets) == {
        "coverage": 0.5,
        "complete": False,
        "missing": "stack",
    }


@pytest.mark.parametrize(
    ("query", "positive"),
    [
        (
            "What was the negotiated price paid by Buyer for GPU X100?",
            "Buyer paid a negotiated price of $100 for X100.",
        ),
        ("What was the audited gross margin on X100?", "The audited gross margin on X100 was 40%."),
        ("What royalty rate did Buyer pay for X100?", "Buyer paid a 5 percent royalty on X100."),
        ("What discount did Buyer negotiate on X100?", "Buyer received a $10 discount on X100."),
    ],
)
def test_financial_screen(query, positive):
    assert d.screen(query, [positive])[0]
    assert not d.screen(query, [positive.replace("X100", "X200")])[0]
    assert not d.screen(query, [query + " Shipments increased 20% and costs fell $20."])[0]
    assert not d.screen(query, [])[0]


def test_general_screen():
    assert d.screen("What software stack works with X100?", ["X100 software stack"])[0]
    assert not d.screen("What software stack works with X100?", ["unrelated hardware"])[0]
