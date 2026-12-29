"""Pinned, local ONNX pair scoring. Downloads run only via the explicit preparation command."""

import hashlib
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model_quint8_avx2.onnx": "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9",
}


def checked_files(root, *, download=False):
    folder = root / "cache/models/msmarco"
    for remote, expected in FILES.items():
        path = folder / Path(remote).name
        if download and not path.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/{REVISION}/{remote}"
            response = httpx.get(url, timeout=90, follow_redirects=True)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != expected:
                raise ValueError("Model download failed integrity check")
            path.write_bytes(response.content)
        if not path.is_file():
            raise FileNotFoundError("Prepare the local reranker as described in docs/retrieval.md")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong model file: {path.name}")
    return folder


class CrossEncoder:
    def __init__(self, root):
        folder = checked_files(root)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.model = ort.InferenceSession(
            str(folder / "model_quint8_avx2.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def score(self, query, passages):
        """Return raw relevance logits, never probabilities of factual support."""
        output = []
        for offset in range(0, len(passages), 8):
            pairs = self.tokenizer.encode_batch([(query, p) for p in passages[offset : offset + 8]])
            if any(len(p.ids) > 512 for p in pairs):
                raise ValueError("Pair exceeds 512 tokens")
            feed = {
                name: np.array([getattr(p, attr) for p in pairs], dtype=np.int64)
                for name, attr in [
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                ]
            }
            output.extend(self.model.run(None, feed)[0].reshape(-1).tolist())
        return output


if __name__ == "__main__":
    print(checked_files(Path.cwd(), download=True))
