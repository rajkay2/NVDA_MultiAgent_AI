"""Observe LangGraph nodes and LangChain tools as local LangSmith RunTrees."""

from threading import RLock

from langchain_core.callbacks import BaseCallbackHandler
from langsmith.run_trees import RunTree


class LocalTrace(BaseCallbackHandler):
    """One observer per request. Record execution metadata only. Never post or patch runs."""

    raise_error = True
    run_inline = True

    def __init__(self):
        self.lock = RLock()
        self.runs = {}

    def _start(self, kind, name, run_id, parent_run_id, metadata):
        with self.lock:
            parent = self.runs.get(parent_run_id)
            info = {
                key: (metadata or {})[key]
                for key in ("langgraph_step", "issuer")
                if key in (metadata or {})
            }
            kwargs = {"name": name, "run_type": kind, "inputs": info, "id": run_id}
            if parent:
                self.runs[run_id] = parent.create_child(name, kind, run_id=run_id, inputs=info)
            else:
                self.runs[run_id] = RunTree(**kwargs, project_name="offline-financial-analysis")

    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, name=None, metadata=None, **kwargs
    ):
        self._start(
            "chain",
            name or (serialized or {}).get("name", "chain"),
            run_id,
            parent_run_id,
            metadata,
        )

    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        self._start("tool", serialized["name"], run_id, parent_run_id, metadata)

    def _finish(self, key, failed):
        with self.lock:
            self.runs[key].end(
                error="execution failed" if failed else None, outputs={"ok": not failed}
            )

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._finish(run_id, False)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, True)

    on_tool_end = on_chain_end
    on_tool_error = on_chain_error

    def export(self):
        first = min(x.start_time for x in self.runs.values())
        return [
            {
                "trace_id": str(x.trace_id),
                "id": str(x.id),
                "parent": str(x.parent_run_id) if x.parent_run_id else None,
                "name": x.name,
                "type": x.run_type,
                **x.inputs,
                "start_ms": round((x.start_time - first).total_seconds() * 1000, 2),
                "duration_ms": round((x.end_time - x.start_time).total_seconds() * 1000, 2),
                "ok": not x.error,
            }
            for x in self.runs.values()
        ]
