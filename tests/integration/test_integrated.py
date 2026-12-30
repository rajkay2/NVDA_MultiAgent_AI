"""Offline integration checks. The executed notebook also exercises real cached CPU models."""

import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import pytest

from nvda_ai.rag.ingestion.engineering import build
from nvda_ai.rag.ingestion.pipeline import ingest
from nvda_ai.rag.retrieval import integrated as engine
from nvda_ai.rag.retrieval.research_plan import make_plan

ROOT = Path(__file__).resolve().parents[2]
DAY = date(2025, 6, 1)


@pytest.fixture(scope="module")
def workspace():
    (ROOT / "cache").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "cache") as tmp:
        root = Path(tmp)
        for folder in ["config", "data/samples"]:
            shutil.copytree(ROOT / folder, root / folder)
        ingest(root, DAY)
        build(root)
        yield root


@pytest.mark.parametrize(
    "text",
    [
        "NVDA revenue last six months",
        "NVDA Q1 FY2025 revenue change",
        "NVIDIA Q1 FY2025 revenue change YoY",
        "AMD H100 revenue",
        "Arm TTM inventory",
        "NVIDIA TTM revenue QoQ",
        "NVDA revenue growth QoQ YoY",
    ],
)
def test_unclear_time_or_scope(tmp_path, text):
    p, a = engine.run(tmp_path, make_plan(text, DAY))
    assert p.status == "clarify" and p.gaps and not a and not p.timings_ms


@pytest.mark.parametrize(
    ("cadence", "kind", "expected"),
    [
        ("QoQ", "absolute", -7),
        ("QoQ", "percentage", Decimal("-21.875")),
        ("YoY", "absolute", 5),
        ("YoY", "percentage", 25),
    ],
)
def test_changes(workspace, cadence, kind, expected):
    plan = make_plan(f"NVIDIA Q1 FY2025 revenue {kind} change {cadence}", DAY)
    p, a = engine.run(workspace, plan)
    assert p.financial.rows[-1]["value"] == expected
    assert a["financial"].nodes["change"].inputs == [
        a["financial"].roots[key] for key in ("claim/0", "claim/1")
    ]
    assert p.financial.rows[-1]["unit"] == ("USD" if kind == "absolute" else "%")


def test_periods(workspace):
    p = make_plan("NVIDIA FY2024 revenue and FY2025 roadmap", DAY)
    assert p.publication_year == 2025 and p.financial.year == 2024
    result, _ = engine.run(
        workspace, make_plan("NVIDIA Q1 FY2025 revenue vs previous quarter", DAY)
    )
    assert [r["value"] for r in result.financial.rows] == [25, 32]
    result, _ = engine.run(workspace, make_plan("NVIDIA quarterly revenue FY2025", DAY))
    assert len(result.financial.future) == 3 and not result.gaps
    assert len(result.financial.rows) == 1
    result, _ = engine.run(workspace, make_plan("NVDA last six quarters revenue", DAY))
    assert result.gaps and not result.financial.future


def test_graph_and_partial(workspace):
    pkg, internal = engine.run(workspace, make_plan("NVDA TTM revenue", DAY))
    graph = internal["financial"]
    node = graph.nodes[graph.roots["claim/0"]]
    assert [graph.nodes[k].amount for k in node.inputs] == [22, 26, 32, 25]
    assert graph.nodes[node.inputs[2]].operation == "subtract"
    assert node.amount == 105 and pkg.financial.rows[0]["value"] == 105
    assert len(graph.nodes) == 7
    with pytest.raises(ValueError, match="differs"):
        graph.calculation("invalid", "sum", node.inputs, 999)
    p, a = engine.run(workspace, make_plan("Arm TTM revenue", DAY))
    assert not p.financial.rows and len(p.financial.partial_sources) == 1
    key = p.financial.partial_sources["claim/0/revenue/0"][0]
    assert a["financial"].nodes[key].source.period_end == date(2025, 3, 31)
    assert "FY2024 Q2" in p.gaps[0]


def test_quality_and_separation(workspace):
    p, a = engine.run(workspace, make_plan("Compare AMD and Arm FY2024 R&D expenditure", DAY))
    assert p.financial.comparison == "QUALIFIED_COMPARISON"
    p, a = engine.run(workspace, make_plan("Compare AMD and NVDA FY2024 revenue", DAY))
    assert p.financial.comparison == "NOT_COMPARABLE"
    assert "300.0000" not in p.model_dump_json()
    assert any(c.observed == 300 for c in a["financial"].report.rows)
    for mode in ("LOCAL_RESEARCH", "PUBLIC_DOCUMENTS"):
        p, _ = engine.run(workspace, make_plan("AMD FY2024 revenue", DAY, mode=mode))
        assert not p.synthetic and p.financial.version is None and not p.financial.rows


def test_date_and_mode_filter():
    plan = make_plan("Who announced Ironwood?", DAY, mode="PUBLIC_DOCUMENTS", publication_year=2025)
    meta = {
        "ticker": "GOOGL",
        "published": "2025-04-09",
        "edition": "2025-04-23",
        "corpus": "public",
        "synthetic": False,
    }
    assert engine.eligible(meta, "public", plan)
    assert not engine.eligible({**meta, "edition": "2025-06-02"}, "public", plan)
    assert not engine.eligible({**meta, "published": "2024-12-01"}, "public", plan)
    with pytest.raises(ValueError):
        engine.eligible(meta, "demo", plan)


class Example:
    def __init__(self, amount, barrier=None):
        self.amount = amount
        self.barrier = barrier

    def search(self, plan, corpus):
        if self.barrier:
            self.barrier.wait(timeout=10)
        hit = engine.Passage(
            id="sample",
            publisher="NVDA",
            url="synthetic",
            published=date(2025, 2, 15),
            edition=date(2025, 2, 15),
            period_end="2024-12-31",
            accession="0000000000-25-000010",
            section="results",
            ordinal=0,
            page=0,
            document_id="doc",
            source_hash="hash",
            category="financial table",
            rank=1,
            snippet="",
            protected=False,
        )
        return engine.Documents(corpus=corpus, hits=[hit]), {
            "sample": f"Metric | USD\nRevenues | {self.amount}"
        }


def test_parallel_workers_and_conflict(monkeypatch, workspace):
    barrier = Barrier(2)
    original = engine.finance

    def synchronized(*args):
        barrier.wait(timeout=10)
        return original(*args)

    plan = make_plan("NVIDIA FY2024 revenue", DAY, documents="Revenues filing")
    with monkeypatch.context() as m:
        m.setattr(engine, "finance", synchronized)
        p, _ = engine.run(workspace, plan, Example(100, barrier))
    assert p.status == "complete" and p.links[0]["check"] == "same filing match"
    assert p.matched_inputs == p.required_inputs == 1
    p, _ = engine.run(workspace, plan, Example(101))
    assert p.status == "partial" and not p.financial.rows
    assert p.matched_inputs == 0 and p.required_inputs == 1
    assert p.financial.comparison == "REVIEW_REQUIRED" and p.links[0]["check"] == "conflict"
    assert engine.category("ROCm software deployment") == "product or context"


def test_missing_documents_keeps_financial(workspace):
    class Unprepared:
        def search(self, *args):
            raise FileNotFoundError

    plan = make_plan("NVIDIA FY2024 revenue", DAY, documents="2025 filing")
    p, _ = engine.run(workspace, plan, Unprepared())
    assert p.status == "partial" and p.financial.rows[0]["value"] == 100
    assert p.paid_api_usd == 0
