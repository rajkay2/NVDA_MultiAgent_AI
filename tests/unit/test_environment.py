"""Offline smoke checks for the Phase 0 workspace."""

import importlib
import sys
from pathlib import Path

import pytest
import yaml

import nvda_ai

ROOT = Path(__file__).resolve().parents[2]


def test_project_install():
    assert sys.version_info[:2] == (3, 12)
    assert Path(nvda_ai.__file__).resolve().parent == ROOT / "src" / "nvda_ai"


@pytest.mark.parametrize(
    "module",
    [
        "langgraph.graph",
        "langgraph.checkpoint.sqlite",
        "langchain",
        "langchain_openai",
        "chromadb",
        "rank_bm25",
        "pypdf",
        "mcp",
        "pandas",
        "numpy",
        "ipykernel",
        "jupyterlab",
    ],
)
def test_offline_import(module):
    importlib.import_module(module)


def test_workspace():
    paths = (ROOT / "config/directories.txt").read_text().splitlines()
    assert paths and len(paths) == len(set(paths))
    assert not [p for p in paths if not (ROOT / p).is_dir()]


def test_default_budget():
    budget = yaml.safe_load((ROOT / "config/budget.yaml").read_text())
    assert budget["paid_runs_enabled"] is False
    assert budget["max_request_usd"] == budget["max_benchmark_usd"] == 0
