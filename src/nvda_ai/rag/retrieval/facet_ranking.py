"""Local retrieval with publisher preference and coverage of distinct evidence needs."""

import re

from .facets import evidence, plan_question
from .integrated import LocalDocuments
from .intent import ALIASES

FOCUS = {
    "stack": "open software stack ROCm",
    "version": "latest version ROCm software stack",
    "models": "Series consisting of both GPUs and platforms",
}


def authors(question):
    return [
        t
        for t, pat in {**ALIASES, "OCI": "oracle|oci"}.items()
        if re.search(r"\b(?:" + pat + r")\b", question, re.IGNORECASE)
    ]


def rerank(plan, hits, texts, *, publisher_only=False):
    req = plan_question(plan.question, plan.cutoff, plan.mode)
    priority = authors(plan.documents)
    remaining = list(hits)
    coverage = {h.id: set(evidence(texts[h.id], req)) for h in hits}
    selected = []
    seen = set()
    while remaining and len(selected) < 5:

        def score(h):
            author = h.publisher in priority
            if publisher_only:
                return (author,)
            return (len(coverage[h.id] - seen), len(coverage[h.id]), author)

        hit = max(remaining, key=score)
        remaining.remove(hit)
        seen.update(coverage[hit.id])
        selected.append(hit.model_copy(update={"rank": len(selected) + 1}))
    return selected


class FacetLibrary(LocalDocuments):
    """Preserve the original ranked list before optional second-stage reranking."""

    def __init__(self, root):
        super().__init__(root)
        self.before = []

    def search(self, plan, corpus):
        docs, texts = super().search(plan, corpus)
        self.before.extend(h.publisher + str(h.ordinal) for h in docs.hits)
        if corpus != "public" or not docs.hits:
            return docs, texts
        req = plan_question(plan.question, plan.cutoff, plan.mode)
        focus = set(req.facets) & FOCUS.keys()
        if not focus:
            return docs, texts
        pool = {h.id: h for h in docs.hits}
        products = re.findall(r"\bMI\d+\w*\b", plan.documents, re.IGNORECASE)
        for facet in sorted(focus):
            query = " ".join([*authors(plan.documents), *products, FOCUS[facet]])
            sub = plan.model_copy(update={"documents": query, "strategy": "BM25-clean"})
            extra, bodies = super().search(sub, corpus)
            for h in extra.hits:
                pool.setdefault(h.id, h)
            texts.update(bodies)
        docs.hits = rerank(plan, pool.values(), texts)
        return docs, {h.id: texts[h.id] for h in docs.hits}

    def compare(self, plan):
        """Six routes on identical cached inputs, independent of graded labels."""
        orders = {}
        for strategy in ["BM25-clean", "F", "Protected", "MMR"]:
            p = plan.model_copy(update={"strategy": strategy})
            docs, texts = super().search(p, "public")
            orders[strategy] = docs.hits
            if strategy == "F":
                orders["hybrid + publisher"] = rerank(p, docs.hits, texts, publisher_only=True)
        orders["hybrid + facets"] = self.search(
            plan.model_copy(update={"strategy": "F"}), "public"
        )[0].hits
        return {name: [h.publisher + str(h.ordinal) for h in hits] for name, hits in orders.items()}
