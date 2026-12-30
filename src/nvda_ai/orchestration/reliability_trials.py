"""Score the frozen 30+20 questions and compare paired execution paths locally."""

import json
from pathlib import Path

from nvda_ai.models.local_finance import inventory

from .financial_benchmark import cases, grade
from .reliable_finance import evaluate, reliable_graph


def dataset(root):
    base = cases(root)
    new = json.loads(
        (root / "evaluation/golden_dataset/financial_03a3_holdout.json").read_text(encoding="utf8")
    )
    data = [
        {**c, "split": split}
        for split, group in [("development", base), ("holdout", new)]
        for c in group
    ]
    if (
        len(base) != 30
        or len(new) != 20
        or [x["id"] for x in data] != [f"A{i:02d}" for i in range(1, 51)]
        or len({x["question"].casefold() for x in data}) != 50
    ):
        raise ValueError("Invalid benchmark split")
    return data


def score(case, result):
    record = grade(case, result)
    attempts = [a for a in result["attempts"] if not a["retry"] and a["protocol"] != "direct"]
    spans = [s for s in result["trace"] if s["type"] == "llm"]
    record.update(
        split=case["split"],
        model_tasks=len(attempts),
        correct_tool=sum(a["proposed"] == [a["expected"]] for a in attempts),
        correct_call=sum(a["valid"] for a in attempts),
        elapsed_s=round(result["trace"][0]["duration_ms"] / 1000, 3),
        trace_ok=len(spans) == record["llm_calls"] and all("reason" in s for s in spans),
    )
    if record["tasks"] != record["direct"] + len(attempts):
        raise ValueError("Selection accounting error")
    return record


def experiment(root, *, refresh=False, explicit_windows=False):
    out = root / "evaluation/results/03a_3"
    if explicit_windows:
        out = out / "explicit"
    out.mkdir(parents=True, exist_ok=True)
    items = dataset(root)
    if refresh:
        models = inventory()
        graph = reliable_graph(root, explicit_windows=explicit_windows)
        routed = reliable_graph(root, fast=False, explicit_windows=explicit_windows)
    rows = []
    results = {}
    paired = []

    def obtain(c, graph, tag):
        path = out / (tag + c["id"] + ".json")
        if refresh:
            result = evaluate(graph, c["question"])
            path.write_text(
                json.dumps(
                    {"question": c["question"], "models": models, "result": result},
                    default=str,
                    indent=2,
                ),
                encoding="utf8",
            )
        data = json.loads(path.read_text(encoding="utf8"))
        if data["question"] != c["question"]:
            raise ValueError("Question changed. Rerun the benchmark.")
        return data["result"]

    for c in items:
        key = c["id"]
        alternate = not explicit_windows and key in {"A01", "A04", "A05"}
        if alternate and key != "A04":
            slow = obtain(c, routed if refresh else None, "model-")
        r = obtain(c, graph if refresh else None, "")
        results[key] = r
        row = score(c, r)
        rows.append(row)
        if alternate:
            if key == "A04":
                slow = obtain(c, routed if refresh else None, "model-")
            control = score(c, slow)
            paired.append(
                {
                    "id": key,
                    "model_s": control["elapsed_s"],
                    "direct_s": row["elapsed_s"],
                    "model_calls": control["llm_calls"],
                    "direct_calls": row["llm_calls"],
                    "identical": slow["report"] == r["report"] and slow["calls"] == r["calls"],
                    "valid": control["passed"],
                }
            )
    return rows, results, paired


if __name__ == "__main__":
    rows, _, pairs = experiment(Path.cwd(), refresh=True)
    print("Final failures", [r["id"] for r in rows if not r["passed"]])
    print("Trace failures", [r["id"] for r in rows if not r["trace_ok"]])
    print(pairs)
    revised, _, _ = experiment(Path.cwd(), refresh=True, explicit_windows=True)
    print("Explicit-window matches", sum(x["passed"] for x in revised))
