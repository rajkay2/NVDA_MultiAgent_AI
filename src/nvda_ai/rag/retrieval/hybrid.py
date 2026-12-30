"""Cost-free retrieval primitives and the seven Notebook 02B configurations."""

import json
import re
from collections import defaultdict
from datetime import date
from time import perf_counter

import numpy as np
from rank_bm25 import BM25Okapi

from ..indexing.documents import COLLECTIONS, digest
from ..indexing.vectors import LocalEncoder, build_index, client_for

CONFIGS = {
    "A": "Dense",
    "B": "BM25",
    "C": "Dense + BM25 + RRF",
    "D": "C + cross-encoder",
    "E": "D + conditional MMR",
    "F": "D + multi-size",
    "G": "F + conditional MMR",
}


def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rank(scores, limit=20):
    return sorted(scores, key=lambda key: -scores[key])[:limit]


def fuse(*lists, k=60):
    scores = defaultdict(float)
    for ranking in lists:
        for position, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (k + position)
    return dict(scores)


def mmr(candidates, logits, vectors, weight=0.7, limit=5):
    """Anchor on the highest logit. Scale remaining relevance to the candidate range."""
    if not candidates or limit <= 0:
        return []
    low = min(logits.values())
    spread = max(logits.values()) - low or 1
    chosen = [candidates[0]]
    while len(chosen) < min(limit, len(candidates)):

        def score(key):
            novelty_penalty = max(float(vectors[key] @ vectors[other]) for other in chosen)
            return weight * (logits[key] - low) / spread - (1 - weight) * novelty_penalty

        chosen.append(max((key for key in candidates if key not in chosen), key=score))
    return chosen


def load_index(folder, *, corpus="public"):
    """Use the persisted Chroma vectors with exact cosine scoring on this small corpus."""
    rows = [
        json.loads(line)
        for line in (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    client = client_for(folder)
    vectors = {}
    try:
        for name in COLLECTIONS:
            result = client.get_collection(name, embedding_function=None).get(
                include=["embeddings"]
            )
            if result["ids"]:
                vectors.update(zip(result["ids"], result["embeddings"], strict=True))
    finally:
        client.close()
    if (
        corpus not in ("public", "demo", "local")
        or set(vectors) != {r["id"] for r in rows}
        or any(
            r["metadata"]["synthetic"] != (corpus == "demo")
            or r["metadata"]["corpus"] != corpus
            or r["metadata"]["content_hash"] != digest(r["text"].encode())
            for r in rows
        )
    ):
        raise ValueError("Index integrity check failed")
    return rows, np.stack([vectors[r["id"]] for r in rows]).astype(np.float32)


def boundary(row):
    m = row["metadata"]
    return m["document_id"], m["page"], m["section"]


def trigrams(row):
    words = terms(row["text"])
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)} or set(words)


def align_children(children, passages):
    """Map the 110-token index to the fixed scoring units using shared text, never labels."""
    grams = {key: trigrams(row) for key, row in passages.items()}
    mapping = []
    for child in children:
        g = trigrams(child)
        group = [key for key, row in passages.items() if boundary(row) == boundary(child)]
        best = max(group, key=lambda key: len(g & grams[key]))
        if not g & grams[best]:
            raise ValueError("Unmatched child passage")
        mapping.append(best)
    return mapping


def collapse(order, mapping):
    return list(dict.fromkeys(mapping[i] for i in order))


def stitch(parts):
    """Remove repeated whitespace-separated overlap from adjacent source excerpts."""
    words = []
    for part in parts:
        incoming = part.split()
        n = min(len(words), len(incoming))
        while n and words[-n:] != incoming[:n]:
            n -= 1
        words.extend(incoming[n:])
    return " ".join(words)


class Retrieval:
    def __init__(self, root, cutoff):
        self.encoder = LocalEncoder(root)
        day = date.fromisoformat(cutoff)
        medium, self.report = build_index(root, "public", day, encoder=self.encoder)
        small, self.small_report = build_index(
            root, "public", day, encoder=self.encoder, limit=110, overlap=16
        )
        rows, self.matrix = load_index(medium)
        children, self.small_matrix = load_index(small)
        self.rows = {r["metadata"]["ticker"] + str(r["metadata"]["ordinal"]): r for r in rows}
        if len(self.rows) != len(rows):
            raise ValueError("This benchmark requires one document per publisher")
        self.keys = list(self.rows)
        self.vectors = dict(zip(self.keys, self.matrix, strict=True))
        self.children = align_children(children, self.rows)
        self.bm25 = BM25Okapi([terms(r["text"]) for r in rows], k1=1.5, b=0.75)
        self.index_bytes = {
            kind: sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
            for kind, folder in [("medium", medium), ("small", small)]
        }

    def parent(self, key, limit=760):
        """Grow a contiguous context around the selected passage within the same section."""
        i = self.keys.index(key)
        lo = hi = i

        def render(left, right):
            return stitch([self.rows[k]["text"] for k in self.keys[left : right + 1]])

        def size(text):
            return len(self.encoder.tokenizer.encode(text, add_special_tokens=False).ids)

        if size(render(i, i)) > limit:
            raise ValueError("Parent budget smaller than anchor")
        while True:
            before = (lo, hi)
            for left, right in [(lo - 1, hi), (lo, hi + 1)]:
                if left < 0 or right >= len(self.keys):
                    continue
                if boundary(self.rows[self.keys[left]]) != boundary(self.rows[key]) or boundary(
                    self.rows[self.keys[right]]
                ) != boundary(self.rows[key]):
                    continue
                if size(render(min(lo, left), max(hi, right))) <= limit:
                    lo, hi = min(lo, left), max(hi, right)
            if before == (lo, hi):
                break
        text = render(lo, hi)
        return {
            "anchor": key,
            "members": self.keys[lo : hi + 1],
            "text": text,
            "tokens": size(text),
            "url": self.rows[key]["metadata"]["url"],
        }

    def search(self, question, reranker, *, diverse=False):
        """Run shared stages once and sum measured path costs per configuration."""
        elapsed = {}

        def timed(name, call):
            t = perf_counter()
            value = call()
            elapsed[name] = (perf_counter() - t) * 1000
            return value

        vector = timed("encode", lambda: self.encoder.encode([question])[0])
        dense = timed(
            "dense", lambda: rank(dict(zip(self.keys, self.matrix @ vector, strict=True)))
        )

        def lexical():
            scores = self.bm25.get_scores(terms(question))
            return rank({k: v for k, v in zip(self.keys, scores, strict=True) if v > 0})

        sparse = timed("bm25", lexical)
        short = timed(
            "short",
            lambda: collapse(
                np.argsort(-(self.small_matrix @ vector), kind="stable")[:20], self.children
            ),
        )
        base = timed("fusion", lambda: rank(fuse(dense, sparse), 15))
        multi = timed("multi", lambda: rank(fuse(dense, sparse, short), 15))

        def rerank(ids):
            scores = reranker.score(question, [self.rows[k]["text"] for k in ids])
            logits = dict(zip(ids, scores, strict=True))
            return rank(logits), logits

        d, ds = timed("base_ce", lambda: rerank(base))
        f, fs = timed("multi_ce", lambda: rerank(multi))
        e = timed("base_mmr", lambda: mmr(d, ds, self.vectors)) if diverse else d
        g = timed("multi_mmr", lambda: mmr(f, fs, self.vectors)) if diverse else f
        orders = {"A": dense, "B": sparse, "C": base, "D": d, "E": e, "F": f, "G": g}
        cost = {"A": elapsed["encode"] + elapsed["dense"], "B": elapsed["bm25"]}
        common = cost["A"] + cost["B"]
        cost["C"] = common + elapsed["fusion"]
        cost["D"] = cost["C"] + elapsed["base_ce"]
        cost["E"] = cost["D"] + elapsed.get("base_mmr", 0)
        cost["F"] = common + elapsed["short"] + elapsed["multi"] + elapsed["multi_ce"]
        cost["G"] = cost["F"] + elapsed.get("multi_mmr", 0)
        return orders, cost
