"""Read-only explorer for the verified Notebook 04 snapshot."""

import json
from html import escape
from pathlib import Path

import streamlit as st
from financial_charts import show_chart


def calculations(key, result, evidence):
    names = list(dict.fromkeys(ref[0] for ref in result["sources"]))
    rows = []

    def add(label, formula, value):
        rows.append((label, formula, value))

    def growth(name, label, field):
        prior = evidence[name]["prior"][field]
        current = evidence[name]["annual"][field]
        rate = (current / prior - 1) * 100
        add(label, f"({current:,} ÷ {prior:,} − 1) × 100", f"{rate:.2f}%")
        return rate

    def margin(name, period):
        data = evidence[name][period]
        items = data if isinstance(data, list) else [data]
        income = sum(r["operating_income"] for r in items)
        sales = sum(r["revenue"] for r in items)
        pct = 100 * income / sales
        label = "TTM" if period == "trailing" else "FY"
        end = max(r["period_end"] for r in items)
        add(f"{name} · {label} to {end}", f"{income:,} ÷ {sales:,} × 100", f"{pct:.2f}%")
        return pct

    if key == "gaps":
        st.info(
            "No calculation is supported. The filings and product releases lack the required inputs."
        )
        return

    st.caption(
        "Amounts in USD millions. FY means fiscal year, TTM means trailing twelve months and pp means percentage points. Differences use unrounded values."
    )
    check = result.get("cross_check")
    if key == "margin":
        st.write(
            "Operating margin equals operating income divided by revenue. TTM uses four quarterly totals."
        )
        for period in ("annual", "trailing"):
            gap = margin("NVDA", period) - margin("AMD", period)
            add("Margin lead", "NVIDIA − AMD", f"{gap:+.2f} pp")
    if key == "cloud":
        gap = growth("GOOGL", "Capital spending", "capex") - growth(
            "GOOGL", "Cloud revenue", "segment"
        )
        add("Growth gap", "Capital spending − Cloud", f"{gap:+.2f} pp")
    if key in ("datacenter", "threat"):
        growth("AMD", "AMD Data Center", "segment")
        if key == "datacenter":
            growth("NVDA", "NVIDIA Data Center", "segment")
            gaps = []
            for period, label in (("prior", "Prior"), ("annual", "Latest")):
                n, a = (evidence[k][period]["segment"] for k in ("NVDA", "AMD"))
                gaps.append(n - a)
                add(label + " gap", f"{n:,} − {a:,}", f"{n - a:,}")
            add("Gap increase", f"{gaps[1]:,} − {gaps[0]:,}", f"{gaps[1] - gaps[0]:+,}")
        else:
            add(
                "Alphabet purchases",
                "Company-wide capital spending",
                f"{evidence['GOOGL']['annual']['capex']:,}",
            )
    if key == "royalties":
        growth("ARM", "Royalty revenue", "royalties")
        growth("ARM", "License and other revenue", "licensing")
        prior = margin("ARM", "prior")
        delta = margin("ARM", "annual") - prior
        add("Operating margin change", "Latest FY − prior FY", f"{delta:+.2f} pp")
    for name in names:
        a = evidence[name]["annual"]
        sales = a["revenue"]
        if key == "growth":
            base = evidence[name]["anchor"]["revenue"]
            rate = 100 * ((sales / base) ** 0.2 - 1)
            add(name + " · CAGR", f"(({sales:,} ÷ {base:,})¹⁄⁵ − 1) × 100", f"{rate:.2f}%")
        if key == "innovation" or check == "rd_intensity":
            add(
                name + " · R&D / sales",
                f"{a['research_and_development']:,} ÷ {sales:,} × 100",
                f"{a['rd_intensity']:.2f}%",
            )
        if key == "cash" or check == "cash_margin":
            add(
                name + " · FCF margin",
                f"({a['operating_cash_flow']:,} − {a['capex']:,}) ÷ {sales:,} × 100",
                f"{a['fcf_pct']:.2f}%",
            )
        if check == "growth":
            growth(name, name + " revenue", "revenue")
        if check == "operating_margin":
            margin(name, "annual")
        if key == "pricing":
            b = evidence[name]["liquidity"]
            add(
                "Free cash flow proxy",
                f"{a['operating_cash_flow']:,} − {a['capex']:,}",
                f"{a['free_cash_flow']:,}",
            )
            add(
                "Net cash",
                f"{b['cash']:,} + {b['liquid_investments']:,} − {b['current_debt']:,} − {b['long_debt']:,}",
                f"{b['net_cash']:,}",
            )
            margin(name, "trailing")
    body = "".join(
        f"<tr><td>{label}</td><td>{formula}</td><td><b>{value}</b></td></tr>"
        for label, formula, value in rows
    )
    st.html(
        f'<table class="fin"><thead><tr><th>Measure</th><th>Calculation</th><th>Result</th></tr></thead><tbody>{body}</tbody></table>'
    )
    if key in ("cash", "pricing") or check == "cash_margin":
        st.caption(
            "Free cash flow (FCF) uses operating cash flow less capital purchases. Net cash uses cash plus liquid investments less current and long-term debt."
        )


def show_financial_analysis():
    path = Path(__file__).parent / "assets/financial_analysis.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.error("Rebuild the Notebook 04 snapshot using dashboard/export_financial_analysis.py.")
        return
    results = data["results"]
    evidence = data["evidence"]
    labels = {k: f"{i:02} · {v['question']}" for i, (k, v) in enumerate(results.items(), 1)}
    key = st.selectbox("Notebook 04 research question", list(results), format_func=labels.get)
    result = results[key]
    st.caption(
        f"Notebook 04   ·   Evidence through {data['as_of']}   ·   Fiscal year ends vary by issuer."
    )
    with st.container(border=True):
        st.badge(
            "Agent finding · " + result["status"].capitalize(),
            color="green" if result["status"] == "qualified" else "orange",
        )
        st.markdown(result["answer"].replace("$", r"\$"))
    if result["status"] in ("blocked", "withheld"):
        return
    show_chart(key, result, evidence)
    st.subheader("Financial calculations")
    calculations(key, result, evidence)
    st.subheader("Supporting evidence")
    rows = []
    for name, group, period, published, url in result["sources"]:
        source = evidence[name][group]
        if group == "trailing":
            source = next(r for r in source if r["period_end"] == period)
        if group == "liquidity":
            period = evidence[name]["annual"]["period_end"]
        elif group == "anchor":
            period = "FY " + period
        label = source.get("product") or source["source_type"]
        rows.append(
            f"<tr><td>{name}</td><td>{group.title()}</td><td>{period}</td><td>{published}</td>"
            f'<td><a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{escape(label)} ↗</a></td></tr>'
        )
    st.html(
        '<div style="overflow-x:auto"><table class="fin"><thead><tr><th>Issuer</th><th>Input</th><th>Period / edition</th><th>Published</th><th>Source</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )
