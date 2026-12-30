import json
from collections import Counter
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvda_ai.rag.retrieval.facets import extract, plan_question
from nvda_ai.rag.retrieval.financial_evidence import Audit
from nvda_ai.rag.retrieval.integrated_benchmark import markers_found, ranking_metrics
from nvda_ai.rag.retrieval.reconciliation import cells, classify
from nvda_ai.rag.retrieval.replay import replay
from nvda_ai.rag.retrieval.research_plan import make_plan
from nvda_ai.rag.retrieval.validated_financial import Report, Source

DAY = date(2025, 6, 1)
ROOT = Path(__file__).resolve().parents[2]


def test_fixed_cases():
    cases = json.loads((ROOT / "evaluation/golden_dataset/integrated_02c_3.json").read_text())
    assert len({x["id"] for x in cases}) == len(cases) == 30
    assert Counter(x["group"] for x in cases) == {
        "lookup": 5,
        "calculation": 4,
        "document": 4,
        "mixed": 6,
        "comparison": 3,
        "commercial": 4,
        "negative": 4,
    }
    for c in cases:
        req = plan_question(c["question"], date.fromisoformat(c["cutoff"]), c["mode"])
        assert req.route == c["route"]
        assert all(not p.issue for p in req.plans)
        if "strategy" in c:
            assert req.plans[0].strategy == c["strategy"]


def test_split_and_dates():
    req = plan_question(
        "Compare NVIDIA and AMD Q1 FY2025 R&D intensity with filings published in 2025", DAY
    )
    assert [list(p.financial.issuers) for p in req.plans] == [["NVDA"], ["AMD"]]
    assert all(p.publication_year == 2025 for p in req.plans)
    p = plan_question("What volume did Oracle announce for 2026?", DAY, "PUBLIC_DOCUMENTS")
    assert p.horizon == 2026 and p.plans[0].publication_year is None
    assert plan_question("NVIDIA revenue Q1 FY2025 vs Q2 FY2024", DAY).plans[0].issue
    assert plan_question("Oracle and AMD discount", DAY).plans[0].strategy == "F"


def test_excerpt_qualifiers():
    req = plan_question(
        "Oracle MI450 deployment volume and start quarter for 2026", DAY, "PUBLIC_DOCUMENTS"
    )
    hit = SimpleNamespace(
        id="p",
        publisher="OCI",
        classification="announcement",
        url="article",
        published=DAY,
        edition=DAY,
        source_hash="hash",
    )
    tail = "OCI expects MI450 initial deployment of 50,000 GPUs starting in calendar Q3 2026 and expanding in 2027."
    text = "Context. " * 60 + tail
    full, released, spans = extract(req, [hit], {"p": text})
    assert full == released == {"volume", "schedule"}
    assert spans[0]["text"] == tail and spans[0]["start"] > 300
    assert not extract(req, [hit], {"p": text.replace("2026", "2028")})[1]
    long_text = "x" * 910 + " " + tail
    full, released, spans = extract(req, [hit], {"p": long_text})
    assert full and not released and not spans


def source():
    return Source(
        ticker="AMD",
        metric="revenue",
        tag="Revenues",
        amount=-1250000,
        unit="USD",
        period_start=date(2024, 4, 1),
        period_end=date(2024, 6, 30),
        filed=date(2024, 8, 1),
        role="input",
        accession="a",
        source_url="issuer",
        accounting_basis="GAAP",
    )


def test_columns():
    h = SimpleNamespace(
        accession="a", url="issuer", publisher="AMD", period_end="2024-06-30", source_hash="hash"
    )
    raw = "Metric | USD millions 2024-04-01/2024-06-30 consolidated | USD thousands 2024-01-01/2024-06-30 consolidated\nRevenues | (1.25) | -1,250"
    q, ytd = cells(h, raw, {})

    def check(c):
        return classify(source(), "consolidated", c)

    assert q.value == ytd.value == Decimal(-1250000)
    assert check(q) == "same filing match" and check(ytd) == "incomparable"
    assert check(replace(q, start=None)) == "partial"
    assert check(replace(q, value=0)) == "conflict"
    assert check(replace(q, unit="EUR")) == "incomparable"
    assert check(replace(q, scope="segment")) == "incomparable"
    assert check(replace(q, tag="Other")) == "insufficient"
    other = replace(q, accession="b", origin="other")
    assert check(other) == "partial"
    assert check(replace(other, independent=True)) == "independent corroboration"
    assert check(replace(q, independent=True)) == "same filing match"


def test_score():
    mrr, ndcg = ranking_metrics({"a": 1, "b": 3}, ["a", "b"])
    assert mrr == 0.5 and 0 < ndcg < 1
    assert markers_found([["expected", "pricing"]], ["expected", "pricing"]) == 0


@pytest.fixture
def graph():
    from nvda_ai.rag.retrieval.financial_evidence import Node

    request = make_plan("AMD revenue FY2024", DAY).financial
    report = Report.model_construct(request=request, rows=[])
    a = Audit(report=report)
    left = a.leaf(source())
    right = a.leaf(source().model_copy(update={"accession": "b", "amount": Decimal(2)}))
    a.nodes["calc"] = Node(operation="subtract", inputs=[left, right], amount=-1250002)
    a.partial["missing"] = ["calc"]
    assert replay(a, []) == 3
    return a


@pytest.mark.parametrize(
    "fault", ["cycle", "extra", "missing", "arity", "amount", "unit", "id", "duplicate", "zero"]
)
def test_graph_rejects(graph, fault):
    node = graph.nodes["calc"]
    left, right = node.inputs
    if fault == "cycle":
        node.inputs[0] = "calc"
    if fault == "extra":
        graph.nodes["unused"] = node
    if fault == "missing":
        del graph.nodes[left]
    if fault == "arity":
        node.inputs.pop()
    if fault == "amount":
        node.amount += 1
    if fault == "unit":
        graph.nodes[left].source.unit = "EUR"
        graph.source_records[left] = graph.nodes[left].source.model_dump_json()
    if fault == "id":
        graph.nodes[left].source.accession = "other"
    if fault == "duplicate":
        node.inputs[1] = left
    if fault == "zero":
        node.operation = "growth"
        graph.nodes[right].amount = graph.nodes[right].source.amount = Decimal(0)
        graph.source_records[right] = graph.nodes[right].source.model_dump_json()
    with pytest.raises(ValueError):
        replay(graph, [])


def test_immutable_leaf(graph):
    with pytest.raises(ValueError):
        graph.leaf(source().model_copy(update={"amount": Decimal(9)}))


def test_direct_claim_replay():
    from nvda_ai.rag.retrieval.validated_financial import Claim, Component

    s = source()
    c = Claim(
        issuer=s.ticker,
        metric=s.metric,
        label="FY2024 Q2",
        scope="consolidated",
        basis="REPORTED",
        status="REPORTED",
        unit=s.unit,
        start=s.period_start,
        end=s.period_end,
        observed=s.amount,
        value=s.amount,
        decision="eligible",
        reason="",
        formula="Reported",
        components=[Component(metric=s.metric, role="input", status="REPORTED", sources=[s])],
    )
    a = Audit(
        report=Report(
            request=make_plan("AMD Q2 FY2024 revenue", DAY).financial, mode="DEMO", rows=[c]
        )
    )
    key = a.leaf(s)
    a.roots["claim/0"] = key
    row = {**a.report.released()[0], "claim_id": "claim/0", "dependency": key}
    assert replay(a, [row]) == 1
    for change in (
        {"value": 0},
        {"formula_version": "unreviewed"},
        {"unit": "EUR"},
        {"start": DAY},
    ):
        with pytest.raises(ValueError):
            replay(a, [{**row, **change}])
    c.formula_version = "unreviewed"
    with pytest.raises(ValueError):
        replay(a, [{**row, "formula_version": c.formula_version}])
