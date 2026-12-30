"""Labels stay outside the agent. Store local execution traces and score per task."""

import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from nvda_ai.models.local_finance import runtime

from .hybrid_finance import build, run


def cases(root):
    return json.loads(
        (root / "evaluation/golden_dataset/financial_03a2.json").read_text(encoding="utf8")
    )


def grade(c, r):
    report = r["report"]
    rows = report["rows"]

    def match(x, y):
        label = y["period"]
        if label == "TTM":
            period = x["period"] == "2024-04-01/2025-03-31"
        elif label in {"QoQ", "YoY"}:
            prior = "2024-10-01/2024-12-31" if label == "QoQ" else "2024-01-01/2024-03-31"
            period = x["label"] == label and x["period"] == f"2025-01-01/2025-03-31 vs {prior}"
        else:
            period = x["label"] == " ".join(reversed(label.split()))
        unit = "%" if y["metric"] in {"rd_intensity", "revenue_percent_change"} else "USD"
        return (
            period
            and x["unit"] == unit
            and x["issuer"] == y["issuer"]
            and x["metric"] == y["metric"]
            and Decimal(str(x["value"])) == Decimal(y["value"])
            and bool(x["citations"] and x["artifact"])
        )

    exact = len(rows) == len(c["rows"]) and all(
        match(x, y) for x, y in zip(rows, c["rows"], strict=True)
    )
    first = [a for a in r["attempts"] if not a["retry"]]
    status = report["status"] == c["status"] and report["action"] == c["action"]
    tools = (
        r["calls"] == c["tools"]
        and len(first) == max(0, len(c["tools"]) - 1)
        and [x["name"] for x in r["trace"] if x["type"] == "tool"] == c["tools"]
        and r["outcome"]["rounds"] <= 5
        and r["outcome"]["retries"] <= 1
    )
    return dict(
        id=c["id"],
        group=c["group"],
        passed=bool(status and tools and exact),
        tools_ok=tools,
        financial_match=exact,
        tasks=len(first),
        correct_tool=sum(a["proposed"] == [a["expected"]] for a in first),
        correct_call=sum(a["valid"] for a in first),
        accepted_without_fallback=r["outcome"]["fallback"] == 0,
        **r["outcome"],
    )


def benchmark(root, *, refresh=True):
    model = "qwen3:4b"
    out = root / "evaluation/results/03a_2"
    out.mkdir(parents=True, exist_ok=True)
    digest = next(m["digest"] for m in runtime("/api/tags")["models"] if m["name"] == model)
    fingerprint = sha256(
        b"".join(
            (root / p).read_bytes()
            for p in [
                "src/nvda_ai/agents/financial_scope.py",
                "src/nvda_ai/orchestration/hybrid_finance.py",
                "src/nvda_ai/tools/native/finance.py",
                "src/nvda_ai/models/local_finance.py",
            ]
        )
    ).hexdigest()
    graph = build(root, model)
    rows = []
    results = {}
    for c in cases(root):
        path = out / (c["id"] + ".json")
        metadata = {
            "question": c["question"],
            "model": model,
            "digest": digest,
            "code": fingerprint,
        }
        saved = json.loads(path.read_text(encoding="utf8")) if path.exists() and not refresh else {}
        reused = saved.get("metadata") == metadata
        if saved.get("metadata") != metadata:
            result = run(graph, c["question"])
            saved = {"metadata": metadata, "result": result}
            path.write_text(json.dumps(saved, default=str, indent=2), encoding="utf8")
        r = saved["result"]
        results[c["id"]] = r
        rows.append({**grade(c, r), "cached": reused})
    return rows, results


if __name__ == "__main__":
    scores, _ = benchmark(Path.cwd(), refresh=True)
    print("Passed", sum(x["passed"] for x in scores), "of", len(scores))
