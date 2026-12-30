"""Evaluate fixed passage IDs. No answers or judgments enter candidate scoring."""

import json
from itertools import combinations
from math import log2

import numpy as np
import pandas as pd

from ..indexing.documents import digest
from .hybrid import CONFIGS

METRICS = ["hit@5", "precision@5", "recall@5", "MRR@5", "NDCG@5"]


def read_labels(root):
    return json.loads(
        (root / "evaluation/golden_dataset/retrieval_02b.json").read_text(encoding="utf-8")
    )


def validate_labels(data, rows):
    questions = data["questions"]
    if len(questions) != 20 or len({q["id"] for q in questions}) != 20:
        raise ValueError("Expected 20 distinct question IDs")
    for ticker, expected in data["fingerprints"].items():
        group = sorted(
            [r["metadata"] for r in rows.values() if r["metadata"]["ticker"] == ticker],
            key=lambda m: m["ordinal"],
        )
        if digest("".join(m["content_hash"] for m in group).encode()) != expected:
            raise ValueError(
                f"{ticker} corpus changed. Review and relabel passages before scoring."
            )
    for q in questions:
        grades = q["grades"]
        if set(grades) - rows.keys() or not set(grades.values()) <= {0, 1, 2, 3}:
            raise ValueError(f"Invalid label for {q['id']}")
        if (3 in grades.values()) != bool(q["answer"]):
            raise ValueError("Direct labels and reference answers disagree")


def quality(order, grades):
    """Binary relevance starts at grade 2. Direct hits require grade 3."""
    if 3 not in grades.values():
        return dict.fromkeys(METRICS, None)
    relevant = {key for key, v in grades.items() if v >= 2}
    labels = [grades.get(k, 0) for k in order]
    top = labels[:5]
    hits = len(set(order[:5]) & relevant)

    def dcg(values):
        return sum((2**v - 1) / log2(i + 2) for i, v in enumerate(values))

    return {
        "hit@5": float(3 in top),
        "precision@5": hits / 5,
        "recall@5": hits / len(relevant),
        "MRR@5": next((1 / i for i, v in enumerate(top, 1) if v >= 2), 0.0),
        "NDCG@5": dcg(top) / dcg(sorted(grades.values(), reverse=True)[:5]),
    }


def evaluate(lab, reranker, data):
    validate_labels(data, lab.rows)
    output = []
    for q in data["questions"]:
        orders, costs = lab.search(q["question"], reranker, diverse=q["diverse"])
        for name in CONFIGS:
            order = orders[name]
            top = order[:5]
            if len(set(order)) != len(order):
                raise ValueError("Repeated evidence identifier")
            sims = [float(lab.vectors[i] @ lab.vectors[j]) for i, j in combinations(top, 2)]
            grades = q["grades"]
            output.append(
                {
                    "id": q["id"],
                    "config": name,
                    "company": q["company"],
                    "answerable": bool(q["answer"]),
                    "diverse": q["diverse"],
                    "mmr_used": q["diverse"] and name in ("E", "G"),
                    "top5": " ".join(top),
                    "grades": " ".join(str(grades.get(k, 0)) for k in top),
                    "first_direct": next(
                        (i for i, k in enumerate(order, 1) if grades.get(k) == 3), None
                    ),
                    "publishers": len({lab.rows[k]["metadata"]["ticker"] for k in top}),
                    "target_in_5": float(
                        any(lab.rows[k]["metadata"]["ticker"] == q["company"] for k in top)
                    ),
                    "redundancy": float(np.mean(sims)) if sims else 0.0,
                    "path_ms": costs[name],
                    **quality(order, grades),
                }
            )
    return pd.DataFrame(output)


def scorecard(results):
    relevant = results[results.answerable]
    scores = relevant.groupby("config")[
        [*METRICS, "redundancy", "target_in_5", "publishers"]
    ].mean()
    scores["median_ms"] = results.groupby("config").path_ms.median()
    scores["p95_ms"] = results.groupby("config").path_ms.quantile(0.95)
    scores["API_USD"] = 0.0
    return scores
