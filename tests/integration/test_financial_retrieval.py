"""Read-only structured retrieval against isolated, fictional 01B snapshots."""

import hashlib
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from pydantic import ValidationError

from nvda_ai.rag.ingestion.engineering import build
from nvda_ai.rag.ingestion.pipeline import ingest
from nvda_ai.rag.retrieval.financial import observe, retrieve, select_slots
from nvda_ai.rag.retrieval.intent import Request, plan

ROOT = Path(__file__).resolve().parents[2]
DAY = date(2025, 6, 1)


@pytest.fixture(scope="module")
def archive():
    (ROOT / "cache").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "cache") as temp:
        root = Path(temp)
        shutil.copytree(ROOT / "config", root / "config")
        shutil.copytree(ROOT / "data/samples", root / "data/samples")
        ingest(root, DAY)
        yield root, build(root)


def test_reference_label_and_rolling_endpoint():
    rows = [
        {
            "fy_end": date(2025, 1, 31),
            "fiscal_label": "FY2024",
            "fiscal_q": 4,
            "expected_end": date(2025, 1, 31),
        }
    ]
    assert select_slots(plan("NVDA FY2024 revenue", DAY), rows) == rows
    assert not select_slots(plan("NVDA FY2025 revenue", DAY), rows)
    assert not select_slots(plan("NVDA TTM revenue FY2024", DAY), [{**rows[0], "fiscal_q": 1}])
    assert plan("NVDA trailing 12 months revenue", DAY).period == "ttm"
    assert plan("AMD QoQ revenue growth", DAY).route == "clarify"


def test_router():
    q = plan("AMD R&D spending over the past three years and ROCm roadmap", DAY)
    assert (q.route, q.count, q.metrics) == ("mixed", 3, ("research_and_development",))
    assert plan("Which GPU is Blackwell?", DAY).route == "document"
    assert plan("Alphabet R&D as a percentage of sales Q1 FY2025", DAY).metrics == ("rd_intensity",)
    assert plan("Compare NVDA and AMD sales last eight quarters", DAY).count == 8
    for text in [
        "AMD MI350 gross margin",
        "NVIDIA TTM inventory",
        "ARM revenue FY2024 and FY2023",
        "NVDA segment revenue",
        "revenue",
        "Google earnings per share",
        "revenue AMD as of 2025-03-31",
    ]:
        assert plan(text, DAY).route == "clarify"
    with pytest.raises(ValidationError):
        Request(
            question="unsafe",
            cutoff=DAY,
            issuers=("AMD",),
            metrics=("drop table facts",),
            route="financial",
        )
    with pytest.raises(ValidationError):
        plan("AMD revenue", DAY, count=21)


def test_policies_and_read_only(archive):
    root, path = archive
    before = hashlib.sha256(path.read_bytes()).digest()

    def check(policy):
        return retrieve(
            root, plan("Compare AMD, Arm, Google and NVIDIA TTM revenue", DAY, policy=policy)
        )

    report = check("standard")
    assert report.synthetic and not report.comparable and report.version == path.stem
    assert [(v.status, v.value) for v in report.rows] == [
        ("DERIVED", 105),
        ("CONFLICT", None),
        ("REPORTED", 210),
        ("INCOMPLETE", None),
    ]
    assert all(v.value is None for v in check("strict").rows)
    assert check("diagnostic").rows[1].diagnostic_value == 314
    assert retrieve(root, plan("Google FY2024 revenue", DAY, policy="strict")).rows[0].value == 200
    assert before == hashlib.sha256(path.read_bytes()).digest()


def test_lineage_and_missing_slots(archive):
    root, _ = archive
    report = retrieve(root, plan("NVDA Q4 FY2024 revenue", DAY))
    row = report.rows[0]
    assert row.value == 32 and len(row.accessions) == 4
    assert set(row.accessions) == {s.accession for s in report.sources}
    assert row.available_on <= row.validation_available_on <= DAY
    assert all(s.filed <= DAY and s.source_url for s in report.sources)
    missing = retrieve(root, plan("Arm last four quarters revenue", DAY))
    assert [v.value for v in missing.rows] == [100, None, None, None]
    assert len(missing.gaps) == 3
    assert retrieve(root, plan("NVDA FY2026 revenue", DAY)).rows[0].status == "INCOMPLETE"


def test_ratios_and_alignment(archive):
    root, _ = archive
    rd = retrieve(root, plan("NVIDIA and AMD Q1 FY2025 R&D intensity", DAY))
    assert rd.comparable and [v.value for v in rd.rows] == [12, 12]
    assert retrieve(root, plan("NVDA Q1 2025 revenue growth", DAY)).rows[0].value == 25
    assert retrieve(root, plan("NVDA calendar Q1 2025 revenue", DAY)).rows[0].value == 25
    for day, expected in [(1, 25), (2, None)]:
        q = plan(
            "NVDA quarterly revenue",
            DAY,
            alignment="exact",
            start=date(2025, 1, day),
            end=date(2025, 3, 31),
        )
        assert retrieve(root, q).rows[0].value == expected


def test_modes_and_cutoff(archive):
    root, path = archive
    q = plan("AMD revenue", DAY)
    assert not retrieve(root, q, "PUBLIC_DOCUMENTS").rows
    assert not retrieve(root, q, "LOCAL_RESEARCH").rows
    assert not retrieve(root, q, version="unknown").rows
    assert not retrieve(root, plan("AMD revenue", date(2025, 5, 31))).rows
    assert not retrieve(root, plan("AMD MI350 revenue", DAY)).rows
    with pytest.raises(ValueError):
        retrieve(root, q, "DIAGNOSTIC", path.stem)
    diagnostic = plan("AMD TTM revenue", DAY, policy="diagnostic")
    with pytest.raises(ValueError):
        retrieve(root, diagnostic, "DIAGNOSTIC")
    assert retrieve(root, diagnostic, "DIAGNOSTIC", path.stem).rows[0].value is None
    local = root / "data/processed/engineering"
    local.mkdir(parents=True)
    shutil.copy2(path, local / path.name)
    assert not retrieve(root, q, "LOCAL_RESEARCH").rows


@pytest.mark.parametrize(
    ("metric", "a", "b", "expected"),
    [
        ("operating margin", 30, 100, 30),
        ("operating margin", 30, 0, None),
        ("free cash flow", 40, 12, 28),
        ("gross margin", 65, 100, 65),
    ],
)
def test_calculation_guards(metric, a, b, expected):
    from nvda_ai.rag.retrieval.intent import REGISTRY

    q = plan("AMD " + metric, DAY)
    slot = {
        "expected_end": date(2024, 12, 31),
        "calendar_source": "annual",
        "fiscal_label": "FY2024",
    }
    facts = [
        {
            "metric": name,
            "period_start": date(2024, 1, 1),
            "period_end": slot["expected_end"],
            "amount": Decimal(value),
            "unit": "USD",
            "status": "REPORTED",
            "available_on": DAY,
            "validation_available_on": DAY,
            "input_accessions": ["example"],
            "accounting_basis": name,
        }
        for name, value in zip(REGISTRY[q.metrics[0]].inputs, [a, b], strict=True)
    ]

    def result():
        return observe(q, "AMD", q.metrics[0], 0, slot, [slot], facts, [])

    assert result().value == expected
    facts[1]["period_start"] = date(2024, 1, 2)
    assert result().status == "UNVERIFIED" and result().value is None
    facts[1]["unit"] = "EUR"
    assert result().value is None
