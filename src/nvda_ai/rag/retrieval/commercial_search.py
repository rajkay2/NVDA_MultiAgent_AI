"""Generalized facet search and isolated local commercial fixture collections."""

import json
from datetime import date
from hashlib import sha256

from rank_bm25 import BM25Okapi

from .commercial_events import matches, parse, stages
from .facet_ranking import FacetLibrary, authors, rerank
from .facets import plan_question
from .hybrid import terms
from .integrated import Documents, LocalDocuments, Passage

EXPANSIONS = {
    "memory": "memory capacity per chip GB",
    "bandwidth": "HBM bandwidth TB/s per chip",
    "sizes": "chip configurations pod sizes",
    "efficiency": "performance-per-watt improvement compared",
    "gpus": "system includes GPUs",
    "cpus": "system includes CPUs",
    "volume": "initial deployment GPUs",
    "schedule": "starting calendar quarter deployment",
    "pricing basis": "performance per dollar current pricing",
    "estimate": "expected cloud instance pricing",
}


def prioritize(plan, hits, texts, synthetic):
    wanted = stages(plan.question)
    if not wanted:
        return list(hits)[:5]
    covered = {
        h.id: {
            e.stage for e in parse(h, texts[h.id], synthetic) if matches(e, plan.question, wanted)
        }
        for h in hits
    }
    remaining = list(hits)
    selected = []
    seen = set()
    while remaining and len(selected) < 5:
        winner = max(remaining, key=lambda h: len(covered[h.id] - seen))
        seen.update(covered[winner.id])
        remaining.remove(winner)
        selected.append(winner.model_copy(update={"rank": len(selected) + 1}))
    return selected


class CommercialSearch(FacetLibrary):
    def search(self, plan, corpus):
        docs, texts = super().search(plan, corpus)
        if corpus != "public" or not docs.hits:
            return docs, texts
        req = plan_question(plan.question, plan.cutoff, plan.mode)
        expansions = sorted(set(req.facets) & EXPANSIONS.keys())
        if not expansions:
            return docs, texts
        pool = {h.id: h for h in docs.hits}
        for name in expansions:
            query = " ".join([*authors(plan.documents), EXPANSIONS[name]])
            sub = plan.model_copy(update={"documents": query, "strategy": "BM25-clean"})
            extra, bodies = LocalDocuments.search(self, sub, corpus)
            for hit in extra.hits:
                pool.setdefault(hit.id, hit)
            texts.update(bodies)
        ordered = rerank(plan, pool.values(), texts)
        ids = {h.id for h in ordered}
        docs.hits = prioritize(
            plan, ordered + [h for h in pool.values() if h.id not in ids], texts, False
        )
        return docs, {h.id: texts[h.id] for h in docs.hits}


class FixtureSearch:
    def __init__(self, root, collection):
        if collection not in {"development", "holdout"}:
            raise ValueError("Unknown fixture collection")
        self.path = f"data/samples/commercial/{collection}.json"
        self.rows = json.loads((root / self.path).read_text(encoding="utf8"))
        self.before = []

    def search(self, plan, corpus):
        if plan.mode != "DEMO" or corpus != "demo" or plan.financial:
            raise ValueError("Fixtures require a standalone DEMO document request")
        rows = [
            r
            for r in self.rows
            if date.fromisoformat(r["published"]) <= plan.cutoff
            and (not plan.publication_year or int(r["published"][:4]) == plan.publication_year)
        ]
        docs = Documents(corpus="demo", eligible=len(rows))
        if not rows:
            return docs, {}
        texts = {r["id"]: r["text"] for r in rows}
        scores = BM25Okapi([terms(r["text"]) for r in rows]).get_scores(terms(plan.documents))
        hits = []
        for i in sorted(range(len(rows)), key=lambda i: -scores[i]):
            r = rows[i]
            hits.append(
                Passage(
                    id=r["id"],
                    classification="announcement",
                    publisher=r["publisher"],
                    url=self.path + "#" + r["id"],
                    published=r["published"],
                    edition=r["published"],
                    section="synthetic",
                    ordinal=i,
                    page=1,
                    document_id=r["id"],
                    source_hash=sha256(r["text"].encode()).hexdigest(),
                    rank=len(hits) + 1,
                    category="commercial",
                    snippet=r["text"][:300],
                    protected=False,
                    period_end="",
                    accession="",
                )
            )
        self.before = [h.id for h in hits[:5]]
        docs.hits = prioritize(plan, hits, texts, True)
        return docs, {h.id: texts[h.id] for h in docs.hits}
