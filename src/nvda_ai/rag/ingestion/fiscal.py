"""Fiscal reference periods for the 01B quality checks."""

import csv
from datetime import date, timedelta
from decimal import Decimal
from itertools import pairwise

from dateutil.relativedelta import relativedelta

DAY = timedelta(days=1)


def _boundaries(start, end):
    # A week-based issuer may add its 53rd week in any quarter. Use a
    # supplied schedule for exact dates. Otherwise assign extra days to Q4.
    if (end - start).days + 1 in (364, 371):
        return [start + timedelta(weeks=13 * i) - DAY for i in range(1, 4)] + [end]
    return [start + relativedelta(months=3 * i) - DAY for i in range(1, 4)] + [end]


def _project(anchor, year):
    if (anchor[1] - anchor[0]).days + 1 in (364, 371):
        start = (
            anchor[1] + DAY + timedelta(weeks=52 * (year - 1))
            if year > 0
            else anchor[0] + timedelta(weeks=52 * year)
        )
        return start, start + timedelta(weeks=52) - DAY
    start = anchor[0] + relativedelta(years=year)
    return start, start + relativedelta(years=1) - DAY


def calendar_rows(ticker, annuals, overrides, cutoff, years):
    """Use supplied or observed years first. Project only unobserved fiscal years."""
    anchors = {}
    for start, end in sorted(annuals):
        if end in anchors and anchors[end][0] != start:
            raise ValueError(f"Conflicting fiscal boundaries for {ticker} {end}")
        anchors[end] = (start, _boundaries(start, end), "annual")
    for start, ends, label in overrides:
        if any(
            not 75 <= (e - s).days + 1 <= 105
            for s, e in zip([start] + [x + DAY for x in ends[:-1]], ends, strict=True)
        ):
            raise ValueError("Invalid quarterly intervals")
        anchors[ends[-1]] = (start, ends, "reference", label)
    if not anchors:
        return
    intervals = sorted((v[0], end) for end, v in anchors.items())
    for prev, nxt in pairwise(intervals):
        if prev[1] >= nxt[0]:
            raise ValueError(f"Overlapping fiscal years for {ticker}")
    # Fill forwards and backwards from the closest observed boundary.
    for distance in range(1, years + 3):
        for pair in intervals:
            for delta in (distance, -distance):
                start, end = _project(pair, delta)
                if any(abs(end - e) < timedelta(days=180) for e in anchors):
                    continue
                anchors[end] = (start, _boundaries(start, end), "projected")
    for end, record in sorted(anchors.items()):
        start, ends, origin = record[:3]
        if end < cutoff - relativedelta(years=years) or start > cutoff:
            continue
        previous = start
        for q, finish in enumerate(ends, 1):
            yield (
                ticker,
                start,
                end,
                record[3] if len(record) > 3 else f"FY{end.year}",
                q,
                previous,
                finish,
                origin,
            )
            previous = finish + DAY


def configure(db, config, folder, cutoff):
    rule = config["reconciliation"]
    limits = [Decimal(str(rule[k])) for k in ("absolute_usd", "relative")]
    if any(not x.is_finite() or x < 0 for x in limits):
        raise ValueError("Invalid reconciliation tolerance")
    db.execute("CREATE TABLE tolerances(absolute_usd DECIMAL(30,4),relative DECIMAL(18,12))")
    db.execute("INSERT INTO tolerances VALUES (?,?)", limits)
    db.execute(
        "CREATE TABLE tag_map(metric VARCHAR, tag VARCHAR, accounting_basis VARCHAR, additive BOOLEAN, PRIMARY KEY(metric,tag))"
    )
    for metric, tags in config["metrics"].items():
        aliases = rule["compatible_tags"].get(metric, {})
        for tag in tags:
            db.execute(
                "INSERT INTO tag_map VALUES (?,?,?,?)",
                [metric, tag, aliases.get(tag, tag), metric in rule["additive"]],
            )
    schedules = {}
    path = folder / "fiscal_calendar.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if date.fromisoformat(row["published"]) <= cutoff:
                    schedules.setdefault(row["ticker"], []).append(
                        (
                            date.fromisoformat(row["fy_start"]),
                            [date.fromisoformat(row[f"q{i}_end"]) for i in range(1, 5)],
                            row["fiscal_label"],
                        )
                    )
    db.execute("""CREATE TABLE fiscal_periods(ticker VARCHAR,fy_start DATE,fy_end DATE,
        fiscal_label VARCHAR,fiscal_q INTEGER,expected_start DATE,expected_end DATE,calendar_source VARCHAR)""")
    for ticker in config["companies"]:
        annuals = db.execute(
            "SELECT DISTINCT period_start,period_end FROM latest_facts WHERE ticker=? AND kind='annual'",
            [ticker],
        ).fetchall()
        rows = list(
            calendar_rows(
                ticker,
                annuals,
                schedules.get(ticker, []),
                cutoff,
                max(config["annual_years"], config["detail_years"]),
            )
        )
        if rows:
            db.executemany("INSERT INTO fiscal_periods VALUES (?,?,?,?,?,?,?,?)", rows)
