"""Read-only LangChain tools. Runtime state owns the cutoff, period windows and evidence."""

from types import SimpleNamespace

from langchain.tools import ToolRuntime, tool

from nvda_ai.agents.financial_scope import GROWTH, HISTORY, LOOKUP, RATIO, TTM, Inputs
from nvda_ai.rag.retrieval.commercial_validation import research
from nvda_ai.rag.retrieval.snapshot_replay import Artifact, restore


def tools_for(root, *, compact=False):
    def make(name, description):
        @tool(name, description=description, response_format="content_and_artifact")
        def lookup(issuer: str, metric: str, period: str, runtime: ToolRuntime):
            """Execute a grounded financial request."""
            state = runtime.state
            scope = state["scope"]
            job = Inputs(issuer=issuer, metric=metric, period=period)
            if job != scope.jobs()[len(state["batches"])] or scope.tool(job) != name:
                raise ValueError("Out of scope tool invocation")
            report, audit = research(
                root,
                scope.query(job),
                state["cutoff"],
                "DEMO",
                SimpleNamespace(before=[]),
                policy="enhanced",
            )
            rows = []
            for row in report["rows"]:
                graph = audit["graphs"][row["branch"]]
                if graph["state"] != "reproduced" or not row["citations"]:
                    raise ValueError("Missing calculation lineage")
                rows.append({**row, "artifact": graph["artifact"]})
            batch = {
                "job": job.model_dump(),
                "tool": name,
                "status": report["support"],
                "rows": rows,
                "gaps": report["gaps"],
                "limitations": report["limitations"],
            }
            content = f"{issuer} {metric} {period} {report['support']}"
            if compact and rows:
                # Only released, replayed observations. Full citations remain in the artifact.
                content += " | DEMO " + " | ".join(
                    f"{r['period']} {r['value']:.4f} {r['unit']} {r['decision']}" for r in rows[:2]
                )
                if len(rows) > 2:
                    content += f" | {len(rows) - 2} more in artifact"
            return content, batch

        return lookup

    @tool(response_format="content_and_artifact")
    def verify_financial_evidence(runtime: ToolRuntime):
        """Check all completed tasks against pinned financial evidence before release."""
        state = runtime.state
        scope = state["scope"]
        batches = state["batches"]
        jobs = scope.jobs()
        if len(jobs) != len(batches):
            raise ValueError("Incomplete evidence")
        checked = 0
        for job, batch in zip(jobs, batches, strict=True):
            if job.model_dump() != batch["job"] or batch["tool"] != scope.tool(job):
                raise ValueError("Incorrect assignment")
            if batch["status"] not in {"supported", "partial"} and batch["rows"]:
                raise ValueError("Withheld financial evidence")
            for row in batch["rows"]:
                sources = row["citations"]
                expected = job.metric + ("_percent_change" if scope.cadence else "")
                if (
                    row["issuer"] != job.issuer
                    or row["metric"] != expected
                    or not sources
                    or any(
                        x["ticker"] != job.issuer
                        or not x["source_url"]
                        or max(x["filed"], x["period_end"]) > state["cutoff"]
                        for x in sources
                    )
                ):
                    raise ValueError("Inconsistent source")
                path = root / "evaluation/results/02c_3a/private" / row["artifact"]
                replay = restore(root, path)
                audit = Artifact.model_validate_json(path.read_bytes()).audit
                if audit.nodes[audit.roots[row["claim_id"]]].amount != row["value"]:
                    raise ValueError("Incorrect financial value")
                if replay["state"] != "reproduced" or replay["version"] != row["snapshot"]:
                    raise ValueError("Calculation replay failed")
                checked += 1
        return "Evidence checks complete", {"checked": checked}

    return [
        make(LOOKUP, "One reported amount for one fiscal period."),
        make(HISTORY, "Multiple past quarters of one metric ending at period."),
        make(GROWTH, "Percentage growth YoY or QoQ for a metric."),
        make(RATIO, "One profitability margin or R&D intensity ratio."),
        make(TTM, "Sum a flow over trailing twelve months ending at period."),
        verify_financial_evidence,
    ]
