"""Controlled local trials on five development tasks, independent of the holdout."""

import json
from datetime import date
from pathlib import Path

from nvda_ai.agents.financial_scope import ground
from nvda_ai.agents.reliable_selector import Selector
from nvda_ai.models.local_finance import inventory, runtime

from .financial_benchmark import cases


def trials(root):
    out = root / "evaluation/results/03a_3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "models.json").write_text(json.dumps(inventory(), indent=2), encoding="utf8")
    questions = {x["id"]: x["question"] for x in cases(root)}
    selected = ("A04", "A16", "A17", "A21", "A22")
    rows = []

    def record(key, variant, selector, **kwargs):
        q = questions[key]
        scope, reason = ground(q, date(2025, 6, 1))
        if not scope:
            raise ValueError(reason)
        result = selector.propose(q, scope, **kwargs)
        if result["reason"] in {"UNAVAILABLE", "TIMEOUT"}:
            raise RuntimeError(result["reason"])
        rows.append(dict(id=key, variant=variant, **result))
        (out / "trials.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        return result

    for tag in ["qwen3:4b", "qwen3:8b"]:
        focused = Selector(root, tag)
        if tag == "qwen3:4b":
            original = Selector(root, tag, improved=False, focused=False)
            improved = Selector(root, tag, focused=False)
            for key in selected:
                initial = record(key, "original", original)
                if not initial["valid"]:
                    for kind in ("unassisted", "assisted"):
                        record(key, "retry", original, repair=kind, previous=initial["reason"])
                record(key, "descriptions", improved)
                record(key, "focused", focused)
        native = Selector(root, tag, native=True)
        for key in ["A04", "A16"]:
            if tag != "qwen3:4b":
                record(key, "focused", focused)
            record(key, "native", native)
        runtime("/api/generate", {"model": tag, "keep_alive": 0, "stream": False})
    return rows


def window_probe(root):
    """Post-hoc diagnostics only. Never feed these into the frozen comparison."""
    selected = {"A06", "A08", "A10", "A11", "A18", "A19"}
    model = Selector(root)
    rows = []
    for c in cases(root):
        if c["id"] in selected:
            scope, _ = ground(c["question"], date(2025, 6, 1))
            rows.append(
                dict(id=c["id"], **model.propose(c["question"], scope, explicit_window=True))
            )
    path = root / "evaluation/results/03a_3/window_probe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf8")
    return rows


if __name__ == "__main__":
    print("Recorded", len(trials(Path.cwd())), "local trials")
