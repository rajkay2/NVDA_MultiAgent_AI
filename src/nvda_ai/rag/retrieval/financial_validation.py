"""Execute the 25 offline 02C.1A examples and keep each actual result for audit."""

import json
from datetime import date, timedelta
from decimal import Decimal

from .financial import snapshot
from .validated_financial import Claim, Component, calculate, comparison_issues, interpret, retrieve


def fixture_result(fixture):
    if "amounts" in fixture:
        parts = [
            Component(
                metric=metric,
                role="fixture",
                amount=Decimal(amount),
                status="REPORTED",
                basis="REPORTED",
                accounting_basis=metric,
                start=date(2024, 1, 1),
                end=date(2024, 12, 31),
            )
            for metric, amount in zip(
                {
                    "gross_margin": ["gross_profit", "revenue"],
                    "operating_margin": ["operating_income", "revenue"],
                    "revenue_growth": ["revenue", "revenue"],
                    "free_cash_flow": ["operating_cash_flow", "capex"],
                }[fixture["metric"]],
                fixture["amounts"],
                strict=True,
            )
        ]
        if fixture["metric"] == "revenue_growth":
            parts[1].start, parts[1].end = date(2023, 1, 1), date(2023, 12, 31)
        value, status, formula, reason = calculate(
            fixture["metric"], parts, fixture.get("capex", "positive_spend")
        )
        return {"value": value, "status": status, "formula": formula, "reason": reason}
    rows = []
    for ticker, weeks, basis in zip(
        ["A", "B"],
        fixture.get("weeks", [52, 52]),
        fixture.get("bases", ["Revenues", "Revenues"]),
        strict=True,
    ):
        end = date(2024, 12, 31)
        start = end - timedelta(weeks=weeks) + timedelta(days=1)
        component = Component(
            metric="revenue",
            role="current",
            status="VERIFIED",
            amount=Decimal(100),
            start=start,
            end=end,
            accounting_basis=basis,
            basis="REPORTED",
        )
        rows.append(
            Claim(
                issuer=ticker,
                metric="revenue",
                label="FY2024",
                scope="consolidated",
                basis="REPORTED",
                status="VERIFIED",
                unit="USD",
                start=start,
                end=end,
                observed=100,
                value=100,
                decision="eligible",
                reason="",
                formula="Reported",
                components=[component],
            )
        )
    issues = comparison_issues(rows)
    return {"comparable": not issues, "issues": issues}


def summarize(report):
    rows = report.rows
    actual = {
        "route": report.request.route,
        "scope": report.request.scope,
        "values": [r.value for r in rows],
        "labels": [r.label for r in rows],
        "comparable": report.comparable,
    }
    if rows:
        first = rows[0]
        actual.update(
            status=first.status,
            basis=first.basis,
            observed=first.observed,
            decision=first.decision,
            components=[p.status for p in first.components],
            missing=[label for p in first.components for label in p.missing],
            sources=sum(len(p.sources) for p in first.components),
        )
    return actual


def run_cases(root):
    spec = json.loads(
        (root / "evaluation/golden_dataset/financial_02c_1a.json").read_text(encoding="utf-8")
    )
    cutoff = date.fromisoformat(spec["cutoff"])
    archive = snapshot(root, "DEMO", cutoff)
    if not archive:
        raise FileNotFoundError("Run 01 and 01B in demo mode first")
    version = archive[0].stem
    results = []
    reports = {}
    for case in spec["cases"]:
        key = case["id"]
        if "fixture" in case:
            source = "fixture"
            actual = fixture_result(case["fixture"])
        else:
            source = "DuckDB"
            request = interpret(case["question"], cutoff, policy=case.get("policy", "standard"))
            reports[key] = retrieve(root, request, version=version)
            actual = summarize(reports[key])
        failed = []
        for field, expected in case["expected"].items():
            if field == "issue":
                if expected not in actual["issues"]:
                    failed.append(field)
            elif field not in actual or actual[field] != expected:
                failed.append(field)
        results.append(
            {
                "id": key,
                "source": source,
                "question": case["question"],
                "passed": not failed,
                "failures": failed,
                "expected": case["expected"],
                "actual": actual,
            }
        )
    return results, reports
