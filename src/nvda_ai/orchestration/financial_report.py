"""03C. Synthesize 03B findings and check drafts against local financial evidence."""

from datetime import date
from types import SimpleNamespace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from nvda_ai.rag.retrieval.commercial_validation import research as lookup

from .financial_supervisor import authorized
from .reliable_finance import FinancialTrace


class State(TypedDict, total=False):
    question: str
    cutoff: date
    package: dict
    plan: list[dict]
    draft: dict
    review: dict
    report: str


def steps(jobs):
    groups = {}
    for job in jobs.values():
        scope = job.scope
        for metric in scope.metrics:
            key = (job.clause, metric)
            item = groups.setdefault(
                key,
                {
                    "clause": job.clause,
                    "metric": metric + ("_percent_change" if scope.cadence else ""),
                    "window": scope.query(
                        next(j for j in scope.jobs() if j.metric == metric)
                    ).split(" ", 1)[1],
                    "count": scope.count,
                    "issuers": [],
                },
            )
            item["issuers"].append(job.issuer)
    return [
        {**item, "operation": "difference" if len(item["issuers"]) > 1 else "lookup"}
        for item in groups.values()
    ]


def aligned(rows):
    keys = {
        (
            r["metric"],
            r["period"],
            r["start"],
            r["end"],
            r["unit"],
            r["basis"],
            r["scope"],
            r["snapshot"],
            r["formula_version"],
            tuple(sorted({c["accounting_basis"] for c in r["citations"] if c["role"] == "input"})),
        )
        for r in rows
    }
    return len(keys) == 1


def execute(plan, findings):
    claims, gaps, differences = {}, [], []
    for step in plan:
        groups = {}
        names = step["issuers"]
        for name in names:
            report = findings[name]["report"]
            rows = [r for r in report["rows"] if r["metric"] == step["metric"]]
            if len(rows) != step["count"]:
                gaps.append(
                    f"{name} {step['window']} — {report['status']} ({len(rows)} of {step['count']} observations)"
                )
            for row in rows:
                ref = f"E{len(claims) + 1}"
                claims[ref] = row
                groups.setdefault(row["period"], {})[name] = ref
        if step["operation"] == "lookup":
            continue
        if len(groups) != step["count"] or any(set(g) != set(names) for g in groups.values()):
            gaps.append(
                f"Comparison withheld for {step['window']} ({', '.join(names)}). Missing or unmatched periods."
            )
            continue
        for period, group in groups.items():
            refs = [group[n] for n in names]
            rows = [claims[k] for k in refs]
            if not aligned(rows):
                gaps.append(
                    f"Comparison withheld for {step['metric']} {period}. Incompatible financial inputs."
                )
                continue
            for ref in refs[1:]:
                base, other = claims[refs[0]], claims[ref]
                differences.append(
                    {
                        "left": ref,
                        "right": refs[0],
                        "value": other["value"] - base["value"],
                        "unit": "percentage points"
                        if base["unit"] in {"%", "percent", "percentage"}
                        else base["unit"],
                    }
                )
    return {"claims": claims, "differences": differences, "gaps": gaps}


def replay(root, job):
    """Regenerate each requested batch from the local snapshot, never a draft path."""
    rows, statuses, notes = [], [], []
    for task in job.scope.jobs():
        result, audit = lookup(
            root,
            job.scope.query(task),
            job.cutoff,
            "DEMO",
            SimpleNamespace(before=[]),
            policy="enhanced",
        )
        statuses.append(result["support"])
        notes.extend(result["gaps"] + result["limitations"])
        for row in result["rows"]:
            graph = audit["graphs"][row["branch"]]
            sources = row["citations"]
            if (
                graph["state"] != "reproduced"
                or not sources
                or row["issuer"] != job.issuer
                or row["decision"] not in {"qualified", "eligible"}
                or not row["value"].is_finite()
                or any(
                    c["ticker"] != job.issuer
                    or not c["source_url"]
                    or max(c["filed"], c["period_end"]) > job.cutoff
                    for c in sources
                )
            ):
                raise ValueError("Invalid financial lineage")
            rows.append({**row, "artifact": graph["artifact"]})
    status = (
        "supported"
        if all(x == "supported" for x in statuses)
        else "partial"
        if rows
        else "conflict"
        if "conflict" in statuses
        else "insufficient"
    )
    return {"rows": rows, "status": status}, notes


def validate(root, state, *, public_replay=None):
    jobs, reason = authorized(state["question"], state["cutoff"])
    package = state["package"]
    expected = steps(jobs)
    if package["mode"] != ("PUBLIC04" if public_replay else "DEMO") or state["plan"] != expected:
        raise ValueError("Unexpected plan or dataset")
    assignments = [job.model_dump(mode="json") for job in jobs.values()]
    if sorted(package["assignments"], key=lambda a: a["issuer"]) != sorted(
        assignments, key=lambda a: a["issuer"]
    ) or set(package["findings"]) != set(jobs):
        raise ValueError("Assignment mismatch")
    verified, notes = {}, []
    for name, job in jobs.items():
        report = package["findings"][name]["report"]
        if report["status"] == "failed" and not report["rows"]:
            verified[name] = {"report": {"status": "failed", "rows": []}}
            continue
        fresh, limitations = public_replay(job) if public_replay else replay(root, job)
        if fresh["rows"] != report["rows"] or fresh["status"] != report["status"]:
            raise ValueError("Evidence differs from local replay")
        verified[name] = {"report": fresh}
        notes.extend(f"{name} — {note}" for note in limitations)
    draft = state["draft"]
    if draft != execute(expected, verified) or list(draft["claims"].values()) != [
        r
        for step in expected
        for name in step["issuers"]
        for r in verified[name]["report"]["rows"]
        if r["metric"] == step["metric"]
    ]:
        raise ValueError("Draft differs from verified findings")
    if package["rows"] != [r for f in package["findings"].values() for r in f["report"]["rows"]]:
        raise ValueError("Inconsistent collection")
    for delta in draft["differences"]:
        left, right = (draft["claims"][delta[k]] for k in ("left", "right"))
        if not aligned([left, right]) or delta["value"] + right["value"] != left["value"]:
            raise ValueError("Invalid comparison")
    statuses = {v["report"]["status"] for v in verified.values()}
    status = (
        "clarify"
        if reason
        else "withheld"
        if not draft["claims"]
        else "partial"
        if draft["gaps"] or statuses != {"supported"}
        else "approved"
    )
    return {
        "status": status,
        "notes": list(dict.fromkeys(notes)),
        "reason": reason,
        "checked": len(draft["claims"]),
    }


def render(state):
    review = state["review"]
    label = (
        "Public filing extracts" if state["package"].get("mode") == "PUBLIC04" else "Fictional DEMO"
    )
    lines = [f"{label} | As of {state['cutoff']} | {review['status']}"]
    if review["status"] in {"blocked", "clarify"}:
        return "\n".join([*lines, review["reason"]])
    draft = state["draft"]
    claims = draft["claims"]
    for ref, r in claims.items():
        lines.append(
            f"[{ref}] {r['issuer']} {r['metric']} {r['period']} = {r['value']} {r['unit']} "
            f"({r['decision']}, {r['reason']})"
        )
    for d in draft["differences"]:
        a, b = d["left"], d["right"]
        lines.append(
            f"{claims[a]['issuer']} [{a}] minus {claims[b]['issuer']} [{b}] "
            f"= {d['value']} {d['unit']}"
        )
    lines.extend(draft["gaps"] + review["notes"])
    for ref, r in claims.items():
        for c in r["citations"]:
            stamp = f"filed {c['filed']}" if "filed" in c else f"period ended {c['period_end']}"
            lines.append(f"[{ref}] {c['accession']} {stamp} · {c['source_url']}")
    return "\n".join(lines)


def build_report(root):
    def planner(s):
        jobs, _ = authorized(s["question"], s["cutoff"])
        return {"plan": steps(jobs)}

    def executor(s):
        try:
            return {"draft": execute(s["plan"], s["package"]["findings"])}
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
            return {"draft": {}}

    def validator(s):
        try:
            return {"review": validate(root, s)}
        except Exception as exc:  # noqa: BLE001 - fail closed at the release boundary
            return {
                "review": {
                    "status": "blocked",
                    "reason": "Financial evidence could not be verified.",
                    "error": type(exc).__name__,
                    "checked": 0,
                }
            }

    graph = StateGraph(State)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("validator", validator)
    graph.add_node("release", lambda s: {"report": render(s)})
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "validator")
    graph.add_edge("validator", "release")
    graph.add_edge("release", END)
    return graph.compile()


def synthesize(root, question, package, cutoff=date(2025, 6, 1)):
    """Return internal audit state and local spans. Only report is user-facing."""
    trace = FinancialTrace()
    with tracing_context(enabled=False):
        state = build_report(root).invoke(
            {"question": question, "cutoff": cutoff, "package": package},
            config={"callbacks": [trace], "run_name": "financial_report"},
        )
    return state, trace.export()
