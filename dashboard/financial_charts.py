"""Interactive views of the same Notebook 04 records used by the calculation tables."""

import streamlit as st


def chart_data(key, result, evidence):
    rows = []
    titles = {
        "growth": "Five-year compound annual revenue growth",
        "margin": "Operating margin by reporting window",
        "innovation": "R&D spending as a share of revenue",
        "cloud": "Alphabet year-over-year growth",
        "datacenter": "Reported Data Center revenue",
        "royalties": "Arm year-over-year revenue growth",
        "cash": "Free cash flow as a share of revenue",
        "pricing": "NVIDIA cash flow and liquidity",
        "threat": "Financial cross-check by product developer",
    }
    money = key in ("pricing", "datacenter")

    def add(label, value, period, detail, series="Latest FY"):
        rows.append(
            {
                "Measure": label,
                "Value": value,
                "Period": period,
                "Detail": detail,
                "Window": series,
                "Display": f"${value:,.2f}B" if money else f"{value:.2f}%",
            }
        )

    for name in dict.fromkeys(ref[0] for ref in result["sources"]):
        e = evidence[name]
        a = e["annual"]
        end = a["period_end"]
        sales = a["revenue"]
        if key == "growth":
            base = e["anchor"]
            rate = 100 * ((sales / base["revenue"]) ** (1 / (a["fy"] - base["fy"])) - 1)
            add(
                name,
                rate,
                f"FY {base['fy']} to {end}",
                f"Revenue ${base['revenue']:,}M → ${sales:,}M",
            )
        elif key == "margin":
            add(name, a["operating_margin"], end, f"Operating income ${a['operating_income']:,}M")
            q = e["trailing"]
            income = sum(r["operating_income"] for r in q)
            revenue = sum(r["revenue"] for r in q)
            add(
                name,
                100 * income / revenue,
                max(r["period_end"] for r in q),
                f"Four quarters · ${income:,}M / ${revenue:,}M",
                "TTM",
            )
        elif key in ("cloud", "royalties"):
            fields = (
                [("Capital spending", "capex"), ("Cloud revenue", "segment")]
                if key == "cloud"
                else [("Royalties", "royalties"), ("License and other", "licensing")]
            )
            for label, field in fields:
                old = e["prior"][field]
                add(
                    label,
                    100 * (a[field] / old - 1),
                    f"{e['prior']['period_end']} to {end}",
                    f"{name} · ${old:,}M → ${a[field]:,}M",
                )
        elif key == "datacenter":
            for window, record in (("Prior FY", e["prior"]), ("Latest FY", a)):
                add(
                    name,
                    record["segment"] / 1000,
                    record["period_end"],
                    f"${record['segment']:,}M",
                    window,
                )
        elif key == "pricing":
            add(
                "Free cash flow", a["free_cash_flow"] / 1000, end, "Annual cash flow less purchases"
            )
            add("Net cash", e["liquidity"]["net_cash"] / 1000, end, "Balance at fiscal year end")
        else:
            metric = {"innovation": "rd_intensity", "cash": "cash_margin"}.get(
                key, result.get("cross_check")
            )
            field, label, amount = {
                "rd_intensity": ("rd_intensity", "R&D intensity", "research_and_development"),
                "cash_margin": ("fcf_pct", "Free cash flow margin", "free_cash_flow"),
                "operating_margin": ("operating_margin", "Operating margin", "operating_income"),
                "growth": ("growth", "Revenue growth", "revenue"),
            }[metric]
            issuer = name
            if key == "threat":
                issuer += " · " + e["product"]["product"]
                titles[key] = label + " by issuer"
            add(issuer, a[field], end, f"Company-wide · ${a[amount]:,}M on ${sales:,}M sales")
    if key in ("growth", "innovation", "cash", "threat"):
        rows.sort(key=lambda row: -row["Value"])
    return titles[key], rows, money


def show_chart(key, result, evidence):
    interaction = {
        "params": [
            {
                "name": "focusRow",
                "select": {"type": "point", "fields": ["Measure"], "toggle": False},
            }
        ],
        "config": {"view": {"stroke": None}},
    }
    encoding = {
        "y": {
            "field": "Measure",
            "type": "nominal",
            "sort": None,
            "title": None,
            "axis": {"domain": False, "ticks": False, "labelPadding": 10},
        },
        "opacity": {"condition": {"param": "focusRow", "value": 1}, "value": 0.32},
    }
    if key == "gaps":
        st.subheader("What the annual extracts disclose")
        fields = {
            "Revenue": "revenue",
            "Operating income": "operating_income",
            "Accelerator units": "accelerator_units",
            "Realized prices": "realized_prices",
            "Switching costs": "switching_costs",
            "TPU unit cost": "tpu_unit_cost",
            "Workload performance": "workload_performance",
            "Accelerator share": "accelerator_market_share",
        }
        rows = []
        for measure, field in fields.items():
            for name, records in evidence.items():
                a = records["annual"]
                available = a.get(field) is not None
                rows.append(
                    {
                        "Measure": measure,
                        "Issuer": name,
                        "Period": a["period_end"],
                        "Coverage": "Reported" if available else "Missing",
                        "Detail": f"${a[field]:,}M" if available else "Unavailable in extract",
                    }
                )
        encoding.update(
            {
                "x": {
                    "field": "Issuer",
                    "type": "nominal",
                    "sort": None,
                    "title": None,
                    "axis": {"orient": "top"},
                },
                "color": {
                    "field": "Coverage",
                    "type": "nominal",
                    "scale": {"domain": ["Reported", "Missing"], "range": ["#087f75", "#cbd5e1"]},
                    "legend": {"orient": "bottom", "title": None},
                },
                "tooltip": [
                    {"field": f, "type": "nominal"}
                    for f in ("Issuer", "Measure", "Period", "Detail")
                ],
            }
        )
        spec = {
            **interaction,
            "mark": {
                "type": "rect",
                "cornerRadius": 4,
                "width": {"band": 0.96},
                "height": {"band": 0.89},
            },
            "height": 350,
            "encoding": encoding,
        }
    else:
        title, rows, money = chart_data(key, result, evidence)
        st.subheader(title)
        windows = list(dict.fromkeys(r["Window"] for r in rows))
        if len(windows) > 1:
            encoding["yOffset"] = {"field": "Window", "type": "nominal", "sort": windows}
            color = {
                "field": "Window",
                "type": "nominal",
                "scale": {"domain": windows, "range": ["#6386ac", "#087f75"]},
                "legend": {"orient": "bottom", "title": None},
            }
        else:
            color = {"value": "#087f75"}
        encoding["x"] = {
            "field": "Value",
            "type": "quantitative",
            "title": "USD billions" if money else "Percent",
            "scale": {"domainMax": max(r["Value"] for r in rows) * 1.25},
            "axis": {"tickCount": 5},
        }
        encoding["tooltip"] = [
            {"field": f, "type": "nominal"}
            for f in ("Measure", "Window", "Period", "Display", "Detail")
        ]
        spec = {
            **interaction,
            "height": 118 + 40 * len(rows),
            "encoding": encoding,
            "layer": [
                {
                    "mark": {"type": "bar", "cornerRadiusEnd": 4, "size": 19},
                    "encoding": {"color": color},
                },
                {
                    "mark": {
                        "type": "text",
                        "align": "left",
                        "dx": 7,
                        "fontWeight": "bold",
                        "fontSize": 13,
                    },
                    "encoding": {"text": {"field": "Display", "type": "nominal"}},
                },
            ],
        }
        spec["layer"][0]["params"] = spec.pop("params")
    st.vega_lite_chart(spec={**spec, "data": {"values": rows}}, width="stretch", key=f"chart_{key}")
    st.caption(
        "Hover for values and reporting dates. Click to highlight a row and double-click to reset."
    )
