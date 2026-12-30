"""03A.1 local inference only. No financial values are generated or released."""

import json
from time import perf_counter
from typing import Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, ValidationError

URL = "http://127.0.0.1:11434"
MODELS = ("qwen3:4b", "qwen3:8b")
SETTINGS = {"num_ctx": 4096, "temperature": 0, "num_predict": 512, "seed": 42, "num_gpu": 0}
Ticker = Literal["NVDA", "AMD", "GOOGL", "ARM"]
Metric = Literal["revenue", "gross_margin", "rd_intensity", "operating_margin"]


class Intent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    issuers: list[Ticker]
    metrics: list[Metric]
    period: str
    action: Literal["lookup", "compare", "clarify"]


SYSTEM = """Extract a research request only. Do not answer it or invent facts.
Extract only companies explicitly in the user message. Never copy names from instructions.
Translate company names into tickers. Preserve requested companies
and metrics in mention order without duplicates. R&D as a share of revenue is rd_intensity.
Normalize fiscal quarters like Q1 FY2025 and years like FY2024. Use an empty string for
missing period, empty lists for missing companies or metrics. Clarify if any required
information is absent. Otherwise compare multiple companies or look up one company.
Return JSON matching the provided schema."""


def require_local(name):
    if name not in MODELS:
        raise ValueError("Only the two approved local Qwen tags are allowed")


def runtime(path, payload=None):
    with httpx.Client(base_url=URL, timeout=240, trust_env=False, follow_redirects=False) as client:
        response = client.get(path) if payload is None else client.post(path, json=payload)
        return response.raise_for_status().json()


def inventory():
    models = {m["name"]: m for m in runtime("/api/tags")["models"]}
    missing = set(MODELS) - models.keys()
    if missing:
        raise RuntimeError(f"Pull the missing models locally first: {sorted(missing)}")
    return [
        {
            "model": name,
            "version": runtime("/api/version")["version"],
            "GB": round(models[name]["size"] / 1e9, 2),
            "digest": models[name]["digest"],
            "quantization": models[name]["details"]["quantization_level"],
        }
        for name in MODELS
    ]


def chat(name, structured=True):
    require_local(name)
    return ChatOllama(
        model=name,
        base_url=URL,
        reasoning=False,
        keep_alive="5m",
        format=Intent.model_json_schema() if structured else "",
        client_kwargs={"trust_env": False, "timeout": 240, "follow_redirects": False},
        **SETTINGS,
    )


def score(message, expected):
    try:
        actual = Intent.model_validate_json(message.content)
    except ValidationError:
        return {"schema_ok": False, "exact": False, "prediction": None}
    fields = {k: getattr(actual, k) == getattr(expected, k) for k in Intent.model_fields}
    return {
        "schema_ok": True,
        "exact": all(fields.values()),
        "prediction": actual.model_dump(),
        **fields,
    }


def infer(model, messages):
    with tracing_context(enabled=False):
        start = perf_counter()
        answer = model.invoke(messages)
        wall = perf_counter() - start
    meta = answer.response_metadata
    seconds = meta.get("eval_duration", 0) / 1e9
    tokens = meta.get("eval_count", 0)
    return answer, {
        "wall_s": round(wall, 3),
        "load_s": round(meta.get("load_duration", 0) / 1e9, 3),
        "prompt_tokens": meta.get("prompt_eval_count"),
        "output_tokens": tokens,
        "tokens_s": round(tokens / seconds, 2) if seconds else None,
        "stop": meta.get("done_reason"),
    }


def cases(root):
    data = json.loads(
        (root / "evaluation/golden_dataset/financial_03a1.json").read_text(encoding="utf8")
    )
    return [(x["id"], x["question"], Intent.model_validate(x["expected"])) for x in data]


def run_model(name, items):
    require_local(name)
    if name not in {m["name"] for m in runtime("/api/tags")["models"]}:
        raise RuntimeError(f"Pull {name} before starting inference")
    # Use one process at a time. Keep separate first-call and structured results.
    model = chat(name)
    rows = []
    try:
        answer, stats = infer(
            chat(name, False),
            [
                SystemMessage(content="Respond with only one ticker symbol."),
                HumanMessage(content="What is NVIDIA's ticker? /no_think"),
            ],
        )
        loaded = next(x for x in runtime("/api/ps")["models"] if x["name"] == name)
        first = dict(
            model=name,
            answer="NVDA" if answer.content.strip() == "NVDA" else "unexpected format or ticker",
            resident_GB=round(loaded["size"] / 1e9, 3),
            vram_bytes=loaded["size_vram"],
            **stats,
        )
        for key, question, expected in items:
            result, timing = infer(
                model,
                [SystemMessage(content=SYSTEM), HumanMessage(content=question + " /no_think")],
            )
            rows.append(
                dict(model=name, id=key, question=question, **timing, **score(result, expected))
            )
        return first, rows
    finally:
        runtime("/api/generate", {"model": name, "keep_alive": 0, "stream": False})
