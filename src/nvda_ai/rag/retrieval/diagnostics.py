"""Notebook 02B.1. Offline retrieval experiments with a versioned judgment overlay."""

import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from .benchmark import quality, read_labels, validate_labels
from .hybrid import collapse, rank, terms

STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "per",
        "the",
        "to",
        "was",
        "what",
        "which",
        "with",
        "s",
    ]
)
PATHS = ("BM25", "BM25-clean", "F", "F-clean", "Weighted", "Protected")


def reviewed(root, rows):
    base = read_labels(root)
    validate_labels(base, rows)
    spec = json.loads(
        (root / "evaluation/golden_dataset/retrieval_02b_1.json").read_text(encoding="utf-8")
    )
    queries = {q["id"]: q for q in base["questions"]}
    for key, patch in spec["revisions"].items():
        q = queries[key]
        q["grades"].update(patch.get("grades", {}))
        for field in ("answer", "question"):
            if field in patch:
                q[field] = patch[field]
    version = spec["version"]
    if version["id"] in queries:
        raise ValueError("Duplicate version question")
    queries[version["id"]] = version
    for q in queries.values():
        grades = q["grades"]
        if (
            set(grades) - rows.keys()
            or not set(grades.values()) <= {0, 1, 2, 3}
            or bool(q["answer"]) != (3 in grades.values())
        ):
            raise ValueError(f"Invalid judgments for {q['id']}")
    for task in spec["bundles"]:
        groups = []
        for name, source in task["facets"].items():
            ids = (
                set(source)
                if isinstance(source, list)
                else {k for k, g in queries[source]["grades"].items() if g == 3}
            )
            if not ids or ids - rows.keys() or any(ids & prev for prev in groups):
                raise ValueError("Each facet needs distinct, valid evidence")
            task["facets"][name] = sorted(ids)
            groups.append(ids)
        if len(groups) < 2:
            raise ValueError("Need multiple facets")
    return list(queries.values()), spec


def clean(text):
    return [t for t in terms(text) if t not in STOP]


def weighted(lists, weights):
    scores = defaultdict(float)
    for order, weight in zip(lists, weights, strict=True):
        for i, key in enumerate(dict.fromkeys(order), 1):
            scores[key] += weight / (60 + i)
    return scores


def protect(order, lexical):
    """Keep lexical top three in five, retaining reranker order among survivors."""
    required = list(dict.fromkeys(lexical))[:3]
    keep = set(required)
    for key in order:
        if len(keep) >= 5:
            break
        keep.add(key)
    return [k for k in dict.fromkeys([*order, *required]) if k in keep]


def search(lab, model, question):
    vector = lab.encoder.encode([question])[0]
    dense = rank(dict(zip(lab.keys, lab.matrix @ vector, strict=True)))
    short = collapse(np.argsort(-(lab.small_matrix @ vector), kind="stable")[:20], lab.children)

    def lexical(tokens):
        scores = lab.bm25.get_scores(tokens)
        return rank({k: v for k, v in zip(lab.keys, scores, strict=True) if v > 0})

    raw, filtered = lexical(terms(question)), lexical(clean(question))
    cache = {}

    def rerank(sparse, weights):
        pool = tuple(rank(weighted([dense, sparse, short], weights), 15))
        if pool not in cache:
            logits = model.score(question, [lab.rows[k]["text"] for k in pool])
            cache[pool] = rank(dict(zip(pool, logits, strict=True)))
        return cache[pool]

    original = rerank(raw, (1, 1, 1))
    stopped = rerank(filtered, (1, 1, 1))
    biased = rerank(filtered, (0.2, 0.6, 0.2))
    paths = [raw, filtered, original, stopped, biased, protect(biased, filtered)]
    return {k: v[:5] for k, v in zip(PATHS, paths, strict=True)}


def direct_rr(order, grades):
    if 3 not in grades.values():
        return None
    return next((1 / i for i, k in enumerate(order[:5], 1) if grades.get(k) == 3), 0.0)


def coverage(order, facets):
    found = set(order[:5])
    missing = [name for name, keys in facets.items() if found.isdisjoint(keys)]
    return {
        "coverage": 1 - len(missing) / len(facets),
        "complete": not missing,
        "missing": ", ".join(missing),
    }


# Require a figure in the same sentence as the financial metric and query anchors.
FINANCIAL = {
    "margin": r"\bmargin[s]?\b",
    "royalty": r"\broyalt(?:y|ies)\b",
    "discount": r"\bdiscounts?\b",
    "price": r"\bpric(?:e|es|ing)\b",
}
PERCENT = r"\d+(?:\.\d+)?\s*(?:%|percent\b)"
MONEY = r"(?:\$|usd\s*)\s*\d|\d\s*(?:usd|dollars)\b"


def screen(question, passages):
    """Text-only abstention heuristic. Passing means review is warranted."""
    tokens = set(clean(question))
    if not tokens or not passages:
        return False, "empty input"
    for metric, pattern in FINANCIAL.items():
        if not re.search(pattern, question.lower()):
            continue
        unit = (
            MONEY if metric == "price" else PERCENT if metric == "margin" else f"{MONEY}|{PERCENT}"
        )
        anchors = {t for t in tokens if any(ch.isdigit() for ch in t)}
        anchors.update(
            w.lower()
            for w in re.findall(r"\b[A-Z][a-zA-Z]+\b", question)
            if w.lower() in tokens and w.lower() not in {"gpu", "cpu", "ai", "us", "usd"}
        )
        qualifiers = tokens & {"audited", "gross", "negotiated", "paid"}
        for passage in passages:
            for sentence in re.split(r"(?<=[.!?])\s+|\n", passage.lower()):
                if (
                    re.search(pattern, sentence)
                    and re.search(unit, sentence)
                    and anchors | qualifiers <= set(terms(sentence))
                ):
                    return True, "financial candidate"
        return False, f"missing qualified {metric} figure"
    overlap = max(len(tokens & set(terms(p))) / len(tokens) for p in passages)
    return overlap >= 0.35, f"best term coverage {overlap:.2f}"


def evaluate(lab, model, questions, bundles):
    rankings, pairs = [], []
    for task in [*questions, *bundles]:
        paths = search(lab, model, task["question"])
        for name, order in paths.items():
            row = {"id": task["id"], "path": name, "top5": " ".join(order)}
            if "facets" in task:
                pairs.append({**row, **coverage(order, task["facets"])})
                continue
            grades = task["grades"]
            passed, reason = screen(task["question"], [lab.rows[k]["text"] for k in order])
            rr = direct_rr(order, grades)
            rankings.append(
                {
                    **row,
                    "grades": " ".join(str(grades.get(k, 0)) for k in order),
                    **quality(order, grades),
                    "direct_MRR@5": rr,
                    "answerable": bool(task["answer"]),
                    "candidate": passed,
                    "reason": reason,
                    "direct_in_candidate": bool(passed and rr),
                }
            )
    return pd.DataFrame(rankings), pd.DataFrame(pairs)


def summarize(results, pairs):
    yes = results[results.answerable]
    no = results[~results.answerable]
    scores = yes.groupby("path")[
        ["hit@5", "precision@5", "recall@5", "MRR@5", "direct_MRR@5", "NDCG@5"]
    ].mean()
    scores["facet_coverage"] = pairs.groupby("path").coverage.mean()
    scores["complete_pairs"] = pairs.groupby("path").complete.sum()
    scores["false_accepts"] = no.groupby("path").candidate.sum()
    scores["false_abstentions"] = (~yes.candidate).groupby(yes.path).sum()
    scores["accepted_without_direct"] = (
        (yes.candidate & ~yes.direct_in_candidate).groupby(yes.path).sum()
    )
    return scores.loc[list(PATHS)]
