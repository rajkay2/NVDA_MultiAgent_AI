"""02C.1A regression suite. No network, credentials or persistent test database."""

import hashlib
import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from nvda_ai.rag.ingestion.engineering import build
from nvda_ai.rag.ingestion.pipeline import ingest
from nvda_ai.rag.retrieval.financial_validation import fixture_result, run_cases
from nvda_ai.rag.retrieval.validated_financial import (
    comparison_issues,
    interpret,
    retrieve,
    worst,
)

ROOT = Path(__file__).resolve().parents[2]
DAY = date(2025, 6, 1)


@pytest.fixture(scope="module")
def suite():
    (ROOT / "cache").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "cache") as tmp:
        root = Path(tmp)
        for folder in ["config", "data/samples", "evaluation/golden_dataset"]:
            shutil.copytree(ROOT / folder, root / folder)
        ingest(root, DAY)
        archive = build(root)
        before = hashlib.sha256(archive.read_bytes()).digest()
        cases, reports = run_cases(root)
        yield root, cases, reports
        assert hashlib.sha256(archive.read_bytes()).digest() == before


@pytest.mark.parametrize("number", range(1, 26))
def test_acceptance(suite, number):
    _, cases, _ = suite
    assert len(cases) == 25
    case = cases[number - 1]
    assert case["id"] == f"V{number:02d}" and case["passed"], case


def test_no_audit_in_release(suite):
    _, _, reports = suite
    assert len(reports) == 19
    for r in reports.values():
        for item in r.released():
            assert item["value"] is not None and item["accessions"]
            assert item["decision"] != "withheld"
            assert not {"observed", "components", "sources"} & item.keys()
    for key in ["V11", "V12", "V16", "V18", "V19"]:
        assert reports[key].released() == []
    assert reports["V10"].released()[0]["reason"]
    assert reports["V11"].rows[0].observed == 300


def test_lineage(suite):
    _, _, reports = suite
    for key in ("V13", "V14", "V15"):
        row = reports[key].rows[0]
        sources = row.components[0].sources
        assert all(s.filed <= DAY and s.source_url and s.unit == "USD" for s in sources)
        assert row.formula_version
    annual = reports["V13"].rows[0].components[0]
    assert [s.amount for s in annual.sources if s.role == "input"] == [200]
    assert sum(s.amount for s in annual.sources if s.role == "verification") == 200
    assert {s.role for s in reports["V14"].rows[0].components[0].sources} == {"input"}


def test_routes_and_windows(suite):
    root, _, _ = suite
    for question in [
        "NVIDIA H200 sales",
        "Arm mobile revenue",
        "AMD revenue in Japan",
        "NVDA data-center sales",
    ]:
        assert interpret(question, DAY).route == "clarify"
    assert interpret("Google last seven fiscal quarters revenue", DAY).count == 7
    assert (
        interpret("AMD R&D spending over the past three years and ROCm roadmap", DAY).route
        == "mixed"
    )
    assert not retrieve(root, interpret("AMD annual revenue", DAY), "LOCAL_RESEARCH").rows
    assert not retrieve(root, interpret("AMD annual revenue", date(2025, 3, 31))).rows
    assert retrieve(root, interpret("NVIDIA revenue growth Q1 FY2025", DAY)).rows[0].value == 25
    rows = retrieve(root, interpret("NVDA quarterly revenue FY2025", DAY)).rows
    assert [r.value for r in rows] == [None, None, None, 25]


def test_formula_guards():
    assert worst(["INCOMPLETE", "UNVERIFIED", "CONFLICT"]) == "CONFLICT"
    assert fixture_result({"metric": "free_cash_flow", "amounts": [40, -12]})["value"] is None
    assert fixture_result({"metric": "free_cash_flow", "amounts": [40, 12]})["value"] == 28
    assert (
        fixture_result(
            {"metric": "free_cash_flow", "amounts": [40, 12], "capex": "signed_outflow"}
        )["value"]
        is None
    )
    assert fixture_result({"metric": "gross_margin", "amounts": [25, -100]})["value"] is None
    assert not fixture_result({"weeks": [53, 52]})["comparable"]


def test_comparison_diagnostics(suite):
    _, _, reports = suite
    assert reports["V07"].comparable
    current, prior = reports["V07"].rows
    longer = prior.model_copy(update={"start": date(2023, 12, 25)})
    assert "duration" in comparison_issues([current, longer], prior_year=True)
    a, b = reports["V17"].rows
    assert comparison_issues([a, b]) == []
    assert "scope" in comparison_issues([a, b.model_copy(update={"scope": "product"})])
    assert "unit" in comparison_issues([a, b.model_copy(update={"unit": "EUR"})])
    assert "eligibility" in comparison_issues([a, b.model_copy(update={"value": None})])
    assert "dates" in comparison_issues([a, b.model_copy(update={"end": DAY})])
