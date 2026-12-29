"""Offline contract and regression checks for commercial evidence."""

import json
from collections import Counter
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvda_ai.rag.retrieval.calendar_probes import fiscal_probe
from nvda_ai.rag.retrieval.commercial_benchmark import dataset
from nvda_ai.rag.retrieval.commercial_events import matches, parse, stages
from nvda_ai.rag.retrieval.commercial_search import FixtureSearch
from nvda_ai.rag.retrieval.commercial_validation import counts, research
from nvda_ai.rag.retrieval.research_plan import make_plan

ROOT = Path(__file__).resolve().parents[2]
DAY = date(2025, 6, 1)


def test_dataset():
    items = dataset(ROOT)
    assert len(items) == len({c["id"] for c in items}) == 90
    assert Counter(c["split"] for c in items) == {"regression": 60, "extension": 24, "unseen": 6}
    assert Counter(c["group"] for c in items[60:]) == {
        "event": 6,
        "configuration": 4,
        "relationships": 6,
        "stages": 4,
        "pricing": 4,
        "verification": 3,
        "verified": 3,
    }
    assert all((c.get("corpus") == "holdout") == (c["split"] == "unseen") for c in items)

    def docs(name):
        return json.loads((ROOT / f"data/samples/commercial/{name}.json").read_text())

    for field in ["id", "text"]:
        assert not {r[field] for r in docs("development")} & {r[field] for r in docs("holdout")}


def extract(q, text):
    h = SimpleNamespace(
        id="sample", publisher="OCI", source_hash="fixture", published=DAY, edition=DAY, url="demo"
    )
    result = [e for e in parse(h, text, True) if matches(e, q, stages(q))]
    assert all(text[e.start : e.end] == e.text for e in result)
    return result


def test_buyer_relationship():
    text = "Oracle discussed MI450 while Meta paid $150 per unit for MI355X from AMD in May 2025."
    assert not extract("What exact price did Oracle pay for MI450?", text)
    assert not extract("What exact price did Oracle pay for MI355X?", text)
    assert not extract("What exact price did AMD pay for MI355X from Meta?", text)
    (event,) = extract("What exact price did Meta pay for MI355X from AMD in May?", text)
    assert (event.buyer, event.seller, event.value, event.unit, event.price_basis) == (
        "Meta",
        "AMD",
        150,
        "USD/unit",
        "paid",
    )
    assert "Oracle" not in event.text


@pytest.mark.parametrize(
    "body",
    [
        "Oracle may have paid $150 for MI450.",
        "Oracle did not pay $150 for MI450.",
        "Oracle expects to pay $150 for MI450.",
        "Oracle paid $150 for MI450 in November 2025.",
        "Oracle paid $150 for MI450 in May 2026.",
        "Oracle quoted $150 per hour for MI450.",
    ],
)
def test_payment_rejections(body):
    assert not extract("What exact price did Oracle pay for MI450?", body)


def test_discount():
    (event,) = extract(
        "What discount did Oracle receive on MI450?",
        "Oracle received a 12% discount on MI450 from AMD.",
    )
    assert (event.stage, event.value, event.unit) == ("discount", 12, "%")


def test_roles_and_configuration():
    text = "Each R100 rack contains 48 B200 GPUs. NVIDIA shipped 20 R100 racks to Meta."
    assert not extract("How many B200 GPUs did NVIDIA ship to Meta?", text)
    assert not extract("How many R100 racks did Meta ship to NVIDIA?", text)
    assert extract("How many R100 racks did NVIDIA ship to Meta?", text)[0].value == 20
    assert extract("How many B200 GPUs does each R100 rack contain?", text)[0].value == 48


def test_plans_and_actuals():
    text = "Oracle will be a launch partner for AMD Instinct MI450 Series GPUs with an initial deployment of 50,000 GPUs starting in calendar Q3 2026."
    assert not extract("How many MI450 GPUs did Oracle take delivery of for 2026?", text)
    assert not extract("What initial MI450 deployment volume did Oracle announce for 2027?", text)
    assert (
        extract("What MI450 deployment volume did Oracle announce for 2026?", text)[0].period
        == "Q3 2026"
    )


def test_independent_stage_requirements():
    lib = FixtureSearch(ROOT, "development")
    r, _ = research(ROOT, "How many MI355X GPUs did Meta order and receive?", DAY, library=lib)
    assert r["support"] == "partial"
    assert r["decisions"] == {"ordered": "insufficient", "shipped": "supported"}
    r, t = research(
        ROOT,
        "What MI450 volume did Oracle order and receive?",
        DAY,
        library=lib,
        policy="diagnostic",
    )
    assert not any(r[k] for k in ["events", "quotes", "rows", "links", "corroboration"])
    assert len(t["diagnostic"]["events"]) == 2
    with pytest.raises(ValueError, match="policy"):
        research(ROOT, "Oracle MI450", DAY, library=lib, policy="invalid")


def test_fixture_boundary():
    lib = FixtureSearch(ROOT, "development")
    p = make_plan("What MI450 volume did AMD ship to Amazon?", DAY)
    with pytest.raises(ValueError, match="DEMO"):
        lib.search(p, "public")
    docs, texts = lib.search(p, "demo")
    assert all(h.published <= DAY for h in docs.hits)
    assert "future" not in texts
    with pytest.raises(ValueError):
        FixtureSearch(ROOT, "unknown")


def test_reconciliation_accounting():
    link = {"source": "s1", "passage": "p", "check": "same filing match"}
    t = {"links": [link, {**link, "passage": "other"}, {"source": "s2", "check": "insufficient"}]}
    metrics = counts({"links": [], "support": "conflict"}, t)
    assert metrics == {
        "required": 2,
        "retrieved_inputs": 1,
        "matched": 1,
        "released_inputs": 0,
        "released_links": 0,
        "withheld_inputs": 2,
        "conflict_withheld": 2,
    }
    with pytest.raises(ValueError):
        counts({"links": [{"source": "s3"}], "support": "supported"}, t)


@pytest.mark.parametrize("weeks", [52, 53])
def test_fiscal_years(weeks):
    first, last, total = fiscal_probe(weeks)
    assert (last - first).days + 1 == 7 * weeks and total == 10
    for offset in [-1, 1]:
        with pytest.raises(ValueError, match="Gap"):
            fiscal_probe(weeks, offset)
