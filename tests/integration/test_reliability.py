"""Offline tests, including adversarial evidence with deliberately plausible numbers."""

import json
import shutil
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from nvda_ai.rag.ingestion.engineering import build
from nvda_ai.rag.ingestion.pipeline import ingest
from nvda_ai.rag.retrieval.claim_support import excerpts, required
from nvda_ai.rag.retrieval.facets import plan_question
from nvda_ai.rag.retrieval.financial_evidence import finance
from nvda_ai.rag.retrieval.provenance import corroborate
from nvda_ai.rag.retrieval.reliability_benchmark import cases, gates
from nvda_ai.rag.retrieval.research_plan import make_plan
from nvda_ai.rag.retrieval.snapshot_replay import Artifact, consecutive, persist, restore

ROOT = Path(__file__).resolve().parents[2]
DAY = date(2025, 6, 1)
ANNOUNCEMENT = "Oracle will launch MI450 with an initial deployment of 50,000 GPUs starting in calendar Q3 2026."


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


def test_fixed_splits():
    all_cases = cases(ROOT)
    assert len({c["id"] for c in all_cases}) == len(all_cases) == 60
    assert Counter(c["split"] for c in all_cases) == {
        "baseline": 30,
        "development": 21,
        "holdout": 9,
    }
    assert Counter(c["group"] for c in all_cases[30:]) == {
        "adoption": 5,
        "price": 4,
        "multiple": 5,
        "identity": 3,
        "period": 4,
        "provenance": 3,
        "amd": 4,
        "temporal": 2,
    }


def extract(q, text, publisher="OCI"):
    req = plan_question(q, DAY, "PUBLIC_DOCUMENTS")
    names, stage = required(q, req)
    h = SimpleNamespace(
        classification="announcement",
        publisher=publisher,
        id="hit",
        url="article",
        source_hash="abc",
        published=DAY,
        edition=DAY,
    )
    return excerpts(req, names, stage, [h], {"hit": text})


@pytest.mark.parametrize(
    ("stage", "verb"),
    [
        ("ordered", "ordered"),
        ("shipped", "shipped"),
        ("deployed", "deployed"),
        ("operational", "operational"),
    ],
)
def test_distinguish_stages(stage, verb):
    q = f"Oracle MI450 {stage} volume"
    assert not extract(q, ANNOUNCEMENT)[0]
    assert extract(q, f"Oracle MI450 {verb} 800 GPUs.")[1] == {"volume"}
    assert not extract(q, f"Oracle MI450 will have {verb} 800 GPUs.")[1]


def test_two_stages_and_discount():
    _, facets = extract("Oracle MI450 planned and shipped volume", ANNOUNCEMENT)
    assert facets == {"planned volume"}
    _, facets = extract("Oracle MI450 volume and exact discount", ANNOUNCEMENT)
    assert facets == {"volume"}
    assert not extract(
        "Oracle MI450 purchase price", "Oracle expects a purchase price of $123 for MI450."
    )[0]
    assert extract("Oracle MI450 purchase price", "Oracle paid $123 for MI450.")[1] == {
        "transaction"
    }


def test_product_binding():
    assert not extract("What exact price did Meta pay for B200?", "Oracle paid $500 for B200.")[0]
    q = "How many Blackwell GPUs in NVIDIA GB200 NVL72?"
    text = "NVIDIA GB200 NVL72 is a rack system. It includes 72 Blackwell GPUs."
    quotes, _ = extract(q, text, "NVDA")
    assert quotes[0]["text"] == text
    assert not extract(q, text.replace("NVL72", "NVL99"), "NVDA")[0]
    assert not extract(q, text, "AMD")[0]
    assert not extract(
        "Oracle MI450 shipment volume", "Oracle MI450 is available. Oracle shipped 800 MI355X GPUs."
    )[0]


def test_calendar():
    periods = [(date(2024, 1, 1), date(2024, 3, 31)), (date(2024, 4, 1), date(2024, 6, 30))]
    consecutive(periods)
    for wrong in [periods[::-1], periods[:1] * 2, [periods[0], (date(2024, 4, 2), periods[1][1])]]:
        with pytest.raises(ValueError, match="fiscal"):
            consecutive(wrong)


def test_restore_and_tamper(workspace):
    plan = make_plan("NVIDIA TTM revenue Q1 FY2025", DAY)
    _, audit = finance(workspace, plan)
    saved = persist(workspace, plan, audit)
    folder = workspace / "evaluation/results/02c_3a/private"
    path = folder / saved["artifact"]
    assert restore(workspace, path)["state"] == "reproduced"
    payload = Artifact.model_validate_json(path.read_bytes())
    root = payload.audit.nodes[payload.audit.roots["claim/0"]]
    root.inputs[:2] = root.inputs[:2][::-1]
    edited = payload.model_dump_json().encode()
    changed = folder / (sha256(edited).hexdigest() + ".json")
    changed.write_bytes(edited)
    with pytest.raises(ValueError, match="fiscal"):
        restore(workspace, changed)
    changed.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Modified"):
        restore(workspace, changed)


def test_snapshot_verification(workspace):
    plan = make_plan("NVIDIA Q1 FY2025 revenue", DAY)
    _, audit = finance(workspace, plan)
    k = audit.roots["claim/0"]
    s = audit.nodes[k].source
    s.source_url = "fictional-alternative"
    audit.source_records[k] = s.model_dump_json()
    audit.report.rows[0].components[0].sources[0].source_url = s.source_url
    with pytest.raises(ValueError, match="pinned DuckDB"):
        persist(workspace, plan, audit)


def test_no_empty_graph_credit(workspace):
    for q, state in [("AMD FY2024 revenue", "empty"), ("Arm Q1 FY2025 TTM revenue", "partial")]:
        p = make_plan(q, DAY)
        assert persist(workspace, p, finance(workspace, p)[1])["state"] == state


def test_independence(workspace):
    for issuer, check in [
        ("NVIDIA", "independent corroboration"),
        ("AMD", "conflict"),
        ("Google", "partial"),
    ]:
        _, audit = finance(workspace, make_plan(f"{issuer} Q1 FY2025 revenue", DAY))
        branches = [(None, {"financial": audit})]
        records, ok = corroborate(workspace, "DEMO", DAY, branches)
        assert records[0]["check"] == check
        assert ok == (check == "independent corroboration")
        assert corroborate(workspace, "PUBLIC_DOCUMENTS", DAY, branches) == ([], False)
        assert corroborate(workspace, "DEMO", date(2025, 5, 20), branches) == ([], False)
    registry = workspace / "config/evidence_origins.json"
    data = json.loads(registry.read_text())
    for o in data["origins"]:
        o["reviewed"] = False
    registry.write_text(json.dumps(data))
    assert corroborate(workspace, "DEMO", DAY, branches) == ([], False)


def test_thresholds():
    item = {
        "direct_rank": 2,
        "mrr5": 0.5,
        "ndcg5": 0.65,
        "passed": True,
        "false_accept": False,
        "false_reject": False,
        "numerical": True,
        "reproduced": 1,
        "released": 1,
        "markers": 1,
        "citations": 1,
        "claims": 1,
        "late": False,
        "contamination": False,
        "usd": 0,
    }
    checks = gates([item] * 60)
    assert not checks["direct MRR@5"] and not checks["nDCG@5"]
