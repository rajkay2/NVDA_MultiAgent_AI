"""Refresh the offline dashboard snapshot after executing Notebook 04 in the project venv."""

import json
from html import escape
from pathlib import Path

from nvda_ai.orchestration.competitive_research import QUESTIONS, evaluate, fetch, needed
from nvda_ai.orchestration.public_finance import AS_OF, ISSUERS, SNAPSHOT, connect, hybrid

ROOT = Path(__file__).resolve().parents[1]


def export():
    notebook = ROOT / "notebooks/04_Strategic_Intelligence/04_Multi_Agent_Financial_Analysis.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8-sig"))["cells"]
    outputs = {
        "".join(out.get("data", {}).get("text/html", []))
        for cell in cells
        for out in cell.get("outputs", [])
    }
    context = hybrid(ROOT)
    with connect(ROOT) as db:
        evidence = {k: fetch(db, k, needed(QUESTIONS, k), context) for k in ISSUERS}

    results = {}
    for i, (key, question) in enumerate(QUESTIONS.items(), 1):
        for check in ("cash_margin", "operating_margin", "growth", "rd_intensity"):
            result = evaluate(key, evidence, check)
            rendered = (
                f"<h4>{i}. {escape(question)}</h4><b>{result['status'].upper()}</b>"
                f"<p>{escape(result['answer'])}</p>"
            )
            if rendered in outputs:
                results[key] = dict(question=question, **result)
                if key == "threat":
                    results[key]["cross_check"] = check
                break
        else:
            raise ValueError(f"Notebook 04 output did not match evidence replay for {key}")

    data = {"as_of": AS_OF, "snapshot": SNAPSHOT, "results": results, "evidence": evidence}
    target = ROOT / "dashboard/assets/financial_analysis.json"
    target.write_text(json.dumps(data, default=str, allow_nan=False, indent=2), encoding="utf-8")
    print(f"Matched {len(results)} Notebook 04 outputs")


if __name__ == "__main__":
    export()
