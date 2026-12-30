"""Offline acceptance tests. The small tokenizer and vectors are test doubles."""

import csv
import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from nvda_ai.rag.indexing.chunks import chunks
from nvda_ai.rag.indexing.documents import Document, documents
from nvda_ai.rag.indexing.vectors import HostedEncoder, build_index, preview
from nvda_ai.rag.ingestion.pipeline import ingest

ROOT = Path(__file__).resolve().parents[2]
DAY = date(2025, 6, 1)


class Fake:
    name = "test-only"
    dimensions = 3

    def __init__(self):
        self.tokenizer = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
        self.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.calls = 0

    def encode(self, texts):
        self.calls += len(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def root():
    (ROOT / "cache").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "cache") as tmp:
        root = Path(tmp)
        shutil.copytree(ROOT / "config", root / "config")
        shutil.copytree(ROOT / "data/samples/offline", root / "data/samples/offline")
        ingest(root, DAY)
        yield root


def test_structure_and_budget():
    text = (
        "[Page 1]\nItem 1. Business\n"
        + "research " * 100
        + "\n[Page 2]\n## Costs\nMetric | USD\n"
        + ("GPU | 10\n" * 15)
    )
    doc = Document("AMD", "10-K", str(DAY), str(DAY), "test", "hash", text)
    records = list(chunks(doc, "demo", Fake().tokenizer, "fake", 16, 3))
    assert len(records) > 4 and len({r.id for r in records}) == len(records)
    assert all(r.metadata["tokens"] <= 16 for r in records)
    assert {r.metadata["page"] for r in records} == {1, 2}
    assert all(r.text.startswith("Metric | USD") for r in records if r.metadata["page"] == 2)
    assert sum(r.text.count("GPU") for r in records) == 15
    with pytest.raises(ValueError):
        list(chunks(doc, "demo", Fake().tokenizer, "fake", 255, 32))


def test_idempotence_and_temporal_isolation(root):
    encoder = Fake()
    folder, stats = build_index(root, "demo", DAY, encoder=encoder)
    assert stats["documents"] == 9 and all(stats["counts"].values())
    assert stats["new_vectors"] == stats["unique_texts"] == encoder.calls
    replay, second = build_index(root, "demo", DAY, encoder=encoder)
    assert (
        replay == folder and second["new_vectors"] == 0 and encoder.calls == stats["unique_texts"]
    )
    earlier, old = build_index(root, "demo", date(2025, 4, 30), encoder=encoder)
    assert earlier != folder and old["documents"] == 4 and old["new_vectors"] == 0
    assert preview(earlier, encoder, "shared_industry_collection", "test") == []
    hits = preview(earlier, encoder, "amd_collection", "example")
    assert hits and all(h["synthetic"] and h["edition_day"] <= 20250430 for h in hits)
    encoder.name = "different-model"
    with pytest.raises(ValueError, match="embedding space"):
        preview(folder, encoder, "amd_collection", "example")


def test_manifest_boundary_and_paid_guard(root):
    manifest = root / "cache/notebook01-demo/document_manifest.csv"
    manifest.write_text(manifest.read_text().replace("True", "False"))
    with pytest.raises(ValueError, match="mismatch"):
        documents(root, "demo", DAY)
    with pytest.raises(PermissionError):
        HostedEncoder(root, None)
    with pytest.raises(FileNotFoundError):
        documents(root, "public", DAY)


def test_public_edition_and_shared_routing(root):
    folder = root / "data/raw/notebook02a"
    folder.mkdir(parents=True)
    with (root / "config/public_documents.csv").open() as src:
        for row in csv.DictReader(src):
            selector = row["selector"].split(".")[-1]
            (folder / (row["ticker"] + ".html")).write_text(
                f"<article class='{selector}'><p>{row['marker']} "
                + ("example " * 100)
                + "</p></article>"
            )
    assert {d.ticker for d in documents(root, "public", date(2025, 4, 15))} == {"NVDA"}
    encoder = Fake()
    folder, report = build_index(root, "public", date(2025, 12, 31), encoder=encoder)
    assert report["documents"] == 5
    result = preview(folder, encoder, "shared_industry_collection", "test", 1)[0]
    assert result["ticker"] == "OCI" and not result["synthetic"]
