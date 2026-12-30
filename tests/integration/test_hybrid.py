"""Offline ranking contracts that do not require model downloads."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from nvda_ai.rag.retrieval.benchmark import quality, read_labels, validate_labels
from nvda_ai.rag.retrieval.hybrid import (
    Retrieval,
    align_children,
    collapse,
    fuse,
    mmr,
    stitch,
    terms,
)
from nvda_ai.rag.retrieval.reranker import checked_files


def test_fusion_and_deduplication():
    assert terms("MI350X + ROCm™ 7") == ["mi350x", "rocm", "7"]
    scores = fuse(["b", "b", "c"], ["c", "a"])
    assert scores["b"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62 + 1 / 61)
    assert collapse([2, 0, 1], ["a", "b", "a"]) == ["a", "b"]


def test_mmr_keeps_anchor_and_removes_repetition():
    vectors = {"a": np.array([1, 0]), "b": np.array([1, 0]), "c": np.array([0, 1])}
    logits = {"a": 1.0, "b": 0.9, "c": 0.8}
    assert mmr(list(vectors), logits, vectors, weight=0.4, limit=2) == ["a", "c"]
    assert mmr(list(vectors), logits, vectors, weight=1, limit=2) == ["a", "b"]
    assert mmr(["a"], {"a": 0}, vectors) == ["a"]


def test_grades():
    gold = {"a": 3, "b": 2, "c": 1}
    assert quality(["a", "b", "c"], gold)["NDCG@5"] == pytest.approx(1)
    q = quality(["c", "b", "x", "y", "z", "a"], gold)
    assert q["hit@5"] == 0 and q["MRR@5"] == 0.5
    assert q["recall@5"] == 0.5 and q["precision@5"] == 0.2
    assert quality(["a"], {"a": 1})["hit@5"] is None


def row(text, section="same"):
    return {
        "text": text,
        "metadata": {"document_id": "doc", "section": section, "page": 0, "url": "sample"},
    }


def test_alignment_and_context():
    rows = {
        "a": row("one two three four"),
        "b": row("three four five six"),
        "c": row("three four five six", "other"),
    }
    assert align_children([row("four five six")], rows) == ["b"]
    assert stitch(["one two three", "two three four"]) == "one two three four"
    lab = Retrieval.__new__(Retrieval)
    lab.keys = list(rows)
    lab.rows = rows
    lab.encoder = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=text.split()))
    )
    assert lab.parent("b", 6)["members"] == ["a", "b"]
    assert lab.parent("b", 4)["members"] == ["b"]


def test_seven_paths():
    lab = Retrieval.__new__(Retrieval)
    lab.keys = [str(i) for i in range(30)]
    lab.rows = {key: row("gpu " + key) for key in lab.keys}
    lab.encoder = SimpleNamespace(encode=lambda _: np.array([[1.0, 0.0]]))
    lab.matrix = np.stack([np.cos(np.arange(30) / 30), np.sin(np.arange(30) / 30)], axis=1)
    lab.small_matrix = lab.matrix[::-1]
    lab.children = lab.keys
    lab.vectors = dict(zip(lab.keys, lab.matrix, strict=True))
    lab.bm25 = BM25Okapi([terms(v["text"]) for v in lab.rows.values()])
    ce = SimpleNamespace(score=lambda q, ps: list(range(len(ps))))
    for diverse in (False, True):
        orders, cost = lab.search("gpu 5", ce, diverse=diverse)
        assert set(orders) == set(cost) == set("ABCDEFG")
        for a, b in [("D", "E"), ("F", "G")]:
            assert orders[a][0] == orders[b][0]
            assert len(orders[b]) == (5 if diverse else 15)
            if not diverse:
                assert orders[a] == orders[b]


def test_reference_set_and_drift():
    data = read_labels(Path(__file__).resolve().parents[2])
    assert len(data["questions"]) == 20
    assert sum(q["answer"] is None for q in data["questions"]) == 4
    assert sum(q["diverse"] for q in data["questions"]) == 4
    with pytest.raises(ValueError, match="corpus changed"):
        validate_labels(data, {})


def test_local_only(tmp_path):
    with pytest.raises(FileNotFoundError):
        checked_files(tmp_path)
