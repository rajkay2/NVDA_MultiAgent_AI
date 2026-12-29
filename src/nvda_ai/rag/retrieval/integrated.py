"""02C.2 parallel evidence retrieval. Only the public projection travels downstream."""

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from ..indexing.vectors import LocalEncoder, build_index
from .diagnostics import clean, protect, screen, weighted
from .financial_evidence import FinancialResult, finance
from .hybrid import align_children, collapse, load_index, mmr, rank, terms
from .intent import ALIASES
from .reranker import CrossEncoder
from .research_plan import ResearchPlan


class Passage(BaseModel):
    classification: Literal["announcement", "filing", "context"] = "context"
    id: str
    publisher: str
    url: str
    published: date
    edition: date
    period_end: str
    accession: str
    section: str
    ordinal: int
    page: int
    document_id: str
    source_hash: str
    category: str
    rank: int
    snippet: str
    protected: bool


class Documents(BaseModel):
    corpus: str
    versions: list[str] = Field(default_factory=list)
    hits: list[Passage] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    advisory: str = ""
    eligible: int = 0


class Package(BaseModel):
    matched_inputs: int = 0
    required_inputs: int = 0
    plan: ResearchPlan
    synthetic: bool | None
    status: Literal["complete", "partial", "clarify", "unavailable"]
    financial: FinancialResult | None = None
    documents: Documents | None = None
    links: list[dict] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    paid_api_usd: Literal[0] = 0


def corpus_for(mode, synthetic):
    if mode == "DIAGNOSTIC":
        if synthetic is None:
            raise ValueError("Diagnostic documents require a matched snapshot")
        return "demo" if synthetic else "local"
    return {"DEMO": "demo", "LOCAL_RESEARCH": "local", "PUBLIC_DOCUMENTS": "public"}[mode]


def eligible(meta, corpus, plan):
    if meta["synthetic"] != (corpus == "demo") or meta["corpus"] != corpus:
        raise ValueError("Document mode mismatch")
    published = date.fromisoformat(meta["published"])
    if max(published, date.fromisoformat(meta["edition"])) > plan.cutoff:
        return False
    if plan.publication_year and published.year != plan.publication_year:
        return False
    publishers = {
        k
        for k, v in ALIASES.items()
        if re.search(r"\b(?:" + v + r")\b", plan.documents, re.IGNORECASE)
    }
    if re.search(r"\b(?:oracle|oci)\b", plan.documents, re.IGNORECASE):
        publishers.add("OCI")
    if not publishers and plan.financial:
        publishers.update(plan.financial.issuers)
    if not publishers:
        return True
    if meta["ticker"] in publishers:
        return True
    return meta["collection"] == "shared_industry_collection" and meta["form"] == "company_article"


def category(text):
    if re.search(
        r"\b(?:\d[\d,]+ (?:[a-z]+\d+\w* )?(?:gpus|accelerators|units)|shipments|initial deployment|deliveries)\b",
        text,
        re.IGNORECASE,
    ):
        return "volume"
    if re.search(r"\b(?:price|pricing|discount|rental)\b", text, re.IGNORECASE):
        return "pricing"
    if re.search(r"ResearchAndDevelopmentExpense|Revenues \|", text):
        return "financial table"
    return "product or context"


class LocalDocuments:
    def __init__(self, root):
        self.root = root
        self.encoder = LocalEncoder(root)
        self.model = CrossEncoder(root)
        self.cache = {}

    def index(self, corpus, cutoff):
        key = (corpus, cutoff)
        if key not in self.cache:
            loaded = []
            for limit, overlap in [(220, 32), (110, 16)]:
                folder, info = build_index(
                    self.root, corpus, cutoff, encoder=self.encoder, limit=limit, overlap=overlap
                )
                rows, vectors = load_index(folder, corpus=corpus)
                loaded.append((rows, vectors, info["version"]))
            self.cache[key] = loaded
        return self.cache[key]

    def search(self, plan, corpus):
        result = Documents(corpus=corpus)
        try:
            (medium, matrix, mv), (short, small, sv) = self.index(corpus, plan.cutoff)
        except (FileNotFoundError, ValueError) as exc:
            if isinstance(exc, ValueError) and "No documents at this cutoff" not in str(exc):
                raise
            result.gaps.append("No prepared documents for the requested corpus and cutoff")
            return result, {}
        result.versions = [mv, sv]
        mids = [i for i, r in enumerate(medium) if eligible(r["metadata"], corpus, plan)]
        kids = [i for i, r in enumerate(short) if eligible(r["metadata"], corpus, plan)]
        if not mids:
            result.gaps.append("No documents match the requested publication year and publishers")
            return result, {}
        rows = {medium[i]["id"]: medium[i] for i in mids}
        result.eligible = len(rows)
        # Compute corpus statistics before filtering to avoid degenerate IDF on tiny subsets.
        bm = BM25Okapi([terms(r["text"]) for r in medium])
        query = plan.documents
        scores = bm.get_scores(terms(query) if plan.strategy == "F" else clean(query))
        lexical = rank({medium[i]["id"]: scores[i] for i in mids if scores[i] > 0})
        reserved = []
        if plan.strategy == "BM25-clean":
            selected = lexical[:5]
        else:
            v = self.encoder.encode([query])[0]
            vectors = {medium[i]["id"]: matrix[i] for i in mids}
            dense = rank(dict(zip(rows, matrix[mids] @ v, strict=True)))
            mapping = align_children([short[i] for i in kids], rows)
            child = collapse(np.argsort(-(small[kids] @ v), kind="stable")[:20], mapping)
            weights = (0.2, 0.6, 0.2) if plan.strategy == "Protected" else (1, 1, 1)
            pool = rank(weighted([dense, lexical, child], weights), 15)
            logits = dict(
                zip(pool, self.model.score(query, [rows[k]["text"] for k in pool]), strict=True)
            )
            order = rank(logits)
            if plan.strategy == "Protected":
                selected = protect(order, lexical)
                reserved = lexical[:3]
            elif plan.strategy == "MMR":
                selected = mmr(order, logits, vectors)
            else:
                selected = order[:5]
        passages = {k: rows[k]["text"] for k in selected}
        passed, reason = screen(query, list(passages.values()))
        result.advisory = reason
        if not passed:
            result.gaps.append("Review document support: " + reason)
        anchors = {
            t
            for t in clean(query)
            if (re.fullmatch(r"[a-z]+\d+[a-z]*", t) and not re.fullmatch(r"(?:fy|cy)\d{4}", t))
            or t in {"roadmap", "rocm", "cuda", "ironwood", "blackwell", "neoverse"}
        }
        missing = anchors - set(terms(" ".join(passages.values())))
        if missing:
            result.gaps.append("Missing document terms: " + ", ".join(sorted(missing)))
        for i, k in enumerate(selected, 1):
            text = passages[k]
            m = rows[k]["metadata"]
            # Keep numeric filing text out of a mixed financial release.
            snippet = (
                ""
                if plan.mode == "DIAGNOSTIC"
                or (
                    plan.financial
                    and m["form"] != "company_article"
                    and (m["table"] or re.search(r"\d", text))
                )
                else text[:300]
            )
            result.hits.append(
                Passage(
                    id=k,
                    publisher=m["ticker"],
                    url=m["url"],
                    published=m["published"],
                    edition=m["edition"],
                    period_end=m["period_end"],
                    accession=m["accession"],
                    section=m["section"],
                    ordinal=m["ordinal"],
                    page=m["page"],
                    document_id=m["document_id"],
                    source_hash=m["sha256"],
                    category=category(text),
                    classification="announcement"
                    if m["form"] == "company_article"
                    else "filing"
                    if m["accession"]
                    else "context",
                    rank=i,
                    snippet=snippet,
                    protected=k in reserved,
                )
            )
        return result, passages


def link_tables(result, audit, documents, texts):
    """Link direct filing rows by issuer, accession, metric, period and USD amount."""
    links = []
    for released in result.rows:
        key = released["claim_id"]
        if key == "change":
            continue
        claim = audit.report.rows[int(key.split("/")[-1])]
        for part in claim.components:
            for s in part.sources:
                if s.role != "input" or s.unit != "USD":
                    continue
                for hit in documents.hits:
                    if not s.accession or (s.ticker, s.accession, str(s.period_end)) != (
                        hit.publisher,
                        hit.accession,
                        hit.period_end,
                    ):
                        continue
                    text = texts[hit.id]
                    if not re.search(r"(?im)^Metric\s*\|\s*USD\s*$", text):
                        continue
                    for raw in re.findall(
                        r"(?im)^" + re.escape(s.tag) + r"\s*\|\s*(-?[\d,]+(?:\.\d+)?)\s*$", text
                    ):
                        match = Decimal(raw.replace(",", "")) == s.amount
                        links.append(
                            {
                                "claim": key,
                                "passage": hit.id,
                                "metric": s.metric,
                                "accession": s.accession,
                                "check": "same filing match" if match else "conflict",
                            }
                        )
    return links


def run(root: Path, plan: ResearchPlan, library=None):
    """Return a downstream package and separate internal audit. No text generation."""
    synthetic = plan.mode == "DEMO" if plan.mode != "DIAGNOSTIC" else None
    package = Package(plan=plan, synthetic=synthetic, status="unavailable")
    if plan.issue:
        package.status = "clarify"
        package.gaps.append(plan.issue)
        return package, {}
    if plan.mode == "DIAGNOSTIC":
        from .financial import snapshot

        pinned = snapshot(root, plan.mode, plan.cutoff, plan.version)
        if not pinned:
            package.gaps.append("No matching diagnostic snapshot")
            return package, {}
        package.synthetic = pinned[1]
    corpus = corpus_for(plan.mode, package.synthetic)
    start = perf_counter()

    def timed(fn, *args):
        begin = perf_counter()
        output = fn(*args)
        return output, round((perf_counter() - begin) * 1000, 2)

    internal = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        financial = executor.submit(timed, finance, root, plan) if plan.financial else None

        def search():
            return (library or LocalDocuments(root)).search(plan, corpus)

        documents = executor.submit(timed, search) if plan.documents else None
        if financial:
            (data, audit), elapsed = financial.result()
            if audit.report.synthetic is not None and audit.report.synthetic != package.synthetic:
                raise ValueError("Financial mode mismatch")
            package.financial = data
            package.timings_ms["financial"] = elapsed
            package.gaps.extend(data.gaps)
            internal["financial"] = audit
        if documents:
            try:
                (docs, texts), elapsed = documents.result()
            except FileNotFoundError:
                package.gaps.append("Prepare the offline models and document cache")
            else:
                if docs.corpus != corpus:
                    raise ValueError("Cross-corpus result")
                package.documents = docs
                package.timings_ms["documents"] = elapsed
                package.gaps.extend(docs.gaps)
                internal["passages"] = texts
                if financial:
                    package.links = link_tables(data, audit, docs, texts)

                    # Distinct source facts, not repeated occurrences in overlapping passages.
                    def identity(c, s):
                        return (c, s.accession, s.metric, str(s.period_end))

                    required = {
                        identity(r["claim_id"], s)
                        for r in data.rows
                        if r["claim_id"] != "change"
                        for p in audit.report.rows[int(r["claim_id"].split("/")[-1])].components
                        for s in p.sources
                        if s.role == "input"
                    }
                    periods = {h.id: h.period_end for h in docs.hits}
                    matched = {
                        (link["claim"], link["accession"], link["metric"], periods[link["passage"]])
                        for link in package.links
                        if link["check"] == "same filing match"
                    }
                    package.required_inputs = len(required)
                    package.matched_inputs = len(required & matched)
                    if (
                        data.rows
                        and re.search(
                            r"\b(?:filings?|revenues?|researchanddevelopmentexpense)\b",
                            plan.documents,
                            re.IGNORECASE,
                        )
                        and not required.issubset(matched)
                    ):
                        package.gaps.append("Some released inputs lack an exact filing table match")
                    if any(link["check"] == "conflict" for link in package.links):
                        package.gaps.append("Conflicting filing amount requires review")
                        data.rows = []
                        data.comparison = "REVIEW_REQUIRED"
    package.timings_ms["total"] = round((perf_counter() - start) * 1000, 2)
    if (
        package.financial
        and (package.financial.rows or any(package.financial.partial_sources.values()))
    ) or (package.documents and package.documents.hits):
        package.status = (
            "partial"
            if package.gaps or (package.financial and package.financial.future)
            else "complete"
        )
    return package, internal
