"""Local-first, content-addressed Chroma indexes. No hosted calls by default."""

import json
import re
from dataclasses import asdict
from datetime import date
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
from tokenizers import Tokenizer

from .chunks import chunks
from .documents import COLLECTIONS, digest, documents, public_documents


def minilm(root, *, download=False):
    model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    model.DOWNLOAD_PATH = (root / "cache/models/minilm").resolve()
    if download:
        model(["local model preparation"])
    folder = model.DOWNLOAD_PATH / "onnx"
    files = (
        "model.onnx",
        "tokenizer.json",
        "config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.txt",
    )
    if not all((folder / name).is_file() for name in files):
        raise FileNotFoundError("Prepare the local encoder first. See docs/indexing.md.")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, model


class LocalEncoder:
    name = "all-MiniLM-L6-v2"
    dimensions = 384

    def __init__(self, root):
        self.tokenizer, self.model = minilm(root)

    def encode(self, texts):
        if any(len(self.tokenizer.encode(t).ids) > 256 for t in texts):
            raise ValueError("Input exceeds MiniLM's context")
        return self.model(texts)


class HostedEncoder:
    """Optional adapter. The caller must explicitly supply an authorized client."""

    name = "openai-text-embedding-3-small"
    dimensions = 1536

    def __init__(self, root, client, *, allow_paid=False):
        if not allow_paid:
            raise PermissionError("Hosted embeddings are disabled by default")
        self.tokenizer, _ = minilm(root)
        self.client = client

    def encode(self, texts):
        result = self.client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [r.embedding for r in sorted(result.data, key=lambda r: r.index)]


def validate(vector, encoder):
    values = np.asarray(vector, dtype=np.float32)
    if values.shape != (encoder.dimensions,) or not np.isfinite(values).all() or not np.any(values):
        raise ValueError("Invalid embedding")
    return values


def client_for(folder):
    return chromadb.PersistentClient(
        path=str(folder), settings=Settings(anonymized_telemetry=False)
    )


def build_index(root: Path, mode: str, cutoff: date, *, encoder=None, limit=220, overlap=32):
    encoder = encoder or LocalEncoder(root)
    if not re.fullmatch(r"[\w.-]+", encoder.name) or encoder.name in (".", ".."):
        raise ValueError("Invalid encoder identifier")
    sources = documents(root, mode, cutoff)
    if not sources:
        raise ValueError("No documents at this cutoff")
    records = {
        c.id: c
        for doc in sources
        for c in chunks(doc, mode, encoder.tokenizer, encoder.name, limit, overlap)
    }
    spec = {
        "mode": mode,
        "cutoff": cutoff.isoformat(),
        "model": encoder.name,
        "dimensions": encoder.dimensions,
        "limit": limit,
        "overlap": overlap,
        "schema": 1,
    }
    version = digest(json.dumps([spec, sorted(records)], sort_keys=True).encode())
    base = root / "knowledge_base/chromadb" / mode / encoder.name
    folder = base / version[:20]
    cache = root / "cache/embeddings" / mode / encoder.name
    cache.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "index.json"
    if index.exists() and json.loads(index.read_text())["version"] != version:
        raise ValueError("Snapshot collision")
    by_hash = {c.metadata["content_hash"]: c.text for c in records.values()}
    missing = [h for h in by_hash if not (cache / f"{h}.npy").exists()]
    for offset in range(0, len(missing), 32):
        batch = missing[offset : offset + 32]
        vectors = encoder.encode([by_hash[h] for h in batch])
        for h, v in zip(batch, vectors, strict=True):
            with (cache / f"{h}.part").open("wb") as f:
                np.save(f, validate(v, encoder), allow_pickle=False)
            (cache / f"{h}.part").replace(cache / f"{h}.npy")
    counts = {}
    client = client_for(folder)
    try:
        for name in COLLECTIONS:
            coll = client.get_or_create_collection(
                name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
            )
            group = [c for c in records.values() if c.metadata["collection"] == name]
            existing = set(coll.get(include=[])["ids"])
            if existing - {c.id for c in group}:
                raise ValueError("Unexpected records in snapshot")
            new = [c for c in group if c.id not in existing]
            for offset in range(0, len(new), 128):
                batch = new[offset : offset + 128]
                arrays = [
                    validate(
                        np.load(cache / (c.metadata["content_hash"] + ".npy"), allow_pickle=False),
                        encoder,
                    )
                    for c in batch
                ]
                coll.upsert(
                    ids=[c.id for c in batch],
                    documents=[c.text for c in batch],
                    metadatas=[c.metadata for c in batch],
                    embeddings=np.stack(arrays),
                )
            counts[name] = coll.count()
            if counts[name] != len(group):
                raise ValueError("Incomplete collection")
    finally:
        client.close()
    report = dict(
        spec,
        version=version,
        documents=len({c.metadata["document_id"] for c in records.values()}),
        chunks=len(records),
        unique_texts=len(by_hash),
        counts=counts,
    )
    if not index.exists():
        with (folder / "chunks.jsonl").open("w", encoding="utf-8") as out:
            for c in records.values():
                out.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        index.write_text(json.dumps(report, indent=2))
    return folder, dict(report, new_vectors=len(missing))


def preview(folder, encoder, collection, query, k=3):
    """Single-collection sanity check. Hybrid ranking is left to Notebook 02B."""
    spec = json.loads((folder / "index.json").read_text())
    if encoder.name != spec["model"] or encoder.dimensions != spec["dimensions"]:
        raise ValueError("Wrong embedding space")
    if not spec["counts"][collection]:
        return []
    client = client_for(folder)
    try:
        coll = client.get_collection(collection, embedding_function=None)
        result = coll.query(
            query_embeddings=[validate(encoder.encode([query])[0], encoder)],
            n_results=min(k, coll.count()),
            include=["metadatas", "distances"],
        )
        return [
            dict(meta, id=key, distance=float(distance))
            for key, meta, distance in zip(
                result["ids"][0], result["metadatas"][0], result["distances"][0], strict=True
            )
        ]
    finally:
        client.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Optional one-time downloads from the repository root"
    )
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()
    if args.model:
        minilm(Path.cwd(), download=True)
    if args.public:
        print([d.ticker for d in public_documents(Path.cwd(), date.today(), download=True)])
