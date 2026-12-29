"""Isolated, fictional 52/53-week fiscal calendars for the 02C.3B notebook."""

from datetime import date, timedelta

import duckdb

from .financial_evidence import Audit
from .replay import replay
from .research_plan import make_plan
from .snapshot_replay import semantics
from .validated_financial import Claim, Component, Report, Source


def fiscal_probe(weeks, offset=0):
    """Offset only the final quarter's start in both tables to test independent continuity."""
    if weeks not in {52, 53}:
        raise ValueError("Expected 52 or 53 weeks")
    first = date(2024, 1, 29)
    last = first + timedelta(weeks=weeks, days=-1)
    plan = make_plan("NVIDIA TTM revenue Q4 FY2025", date(2025, 6, 1))
    a = Audit(report=Report(request=plan.financial, mode="DEMO", synthetic=True))
    with duckdb.connect(":memory:") as db:
        db.execute("""CREATE TABLE fiscal_periods(ticker VARCHAR, fy_start DATE, fy_end DATE,
            fiscal_q INTEGER, expected_start DATE, expected_end DATE)""")
        db.execute("""CREATE TABLE mapped_facts(ticker VARCHAR,metric VARCHAR,accession VARCHAR,
            period_start DATE,period_end DATE,filed DATE,amount DECIMAL(16,4),unit VARCHAR,
            tag VARCHAR,source_url VARCHAR,accounting_basis VARCHAR)""")
        sources = []
        for i in range(4):
            start = first + timedelta(weeks=13 * i, days=offset if i == 3 else 0)
            end = last if i == 3 else first + timedelta(weeks=13 * (i + 1), days=-1)
            db.execute(
                "INSERT INTO fiscal_periods VALUES (?,?,?,?,?,?)",
                ["NVDA", first, last, i + 1, start, end],
            )
            s = Source(
                ticker="NVDA",
                metric="revenue",
                period_start=start,
                period_end=end,
                accession=f"fictional-{i}",
                amount=i + 1,
                unit="USD",
                tag="Revenues",
                filed=end + timedelta(days=25),
                source_url="synthetic-calendar",
                accounting_basis="Revenues",
                role="input",
            )
            sources.append(s)
            db.execute(
                "INSERT INTO mapped_facts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [
                    s.ticker,
                    s.metric,
                    s.accession,
                    start,
                    end,
                    s.filed,
                    s.amount,
                    s.unit,
                    s.tag,
                    s.source_url,
                    s.accounting_basis,
                ],
            )
        component = Component(
            metric="revenue",
            role="input",
            status="REPORTED",
            sources=sources,
            amount=10,
            start=first,
            end=last,
        )
        a.report.rows.append(
            Claim(
                issuer="NVDA",
                metric="revenue",
                label="FY2025 Q4",
                scope="consolidated",
                basis="CALCULATED",
                status="REPORTED",
                unit="USD",
                start=first,
                end=last,
                observed=10,
                value=10,
                decision="qualified",
                reason="Fictional calendar",
                formula="sum",
                components=[component],
            )
        )
        root = a.calculation("ttm", "sum", [a.leaf(s) for s in sources])
        a.roots["claim/0"] = root
        replay(a, [{**a.report.released()[0], "claim_id": "claim/0", "dependency": root}])
        semantics(db, plan, a)
        return first, last, a.nodes[root].amount
