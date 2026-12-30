"""Notebook 04. One bounded research plan, parallel issuer tools and per-question replay."""

from typing import Annotated, Literal, TypedDict

from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field

from .financial_system import local, plan_with_diagnostics
from .financial_team import merge
from .public_finance import AS_OF, ISSUERS, SNAPSHOT, connect, hybrid
from .reliable_finance import FinancialTrace

QUESTIONS = {
    "growth": "Which company sustained the fastest five-year revenue growth?",
    "margin": "How much does NVIDIA's operating margin exceed AMD's?",
    "innovation": "Who reinvests the largest share of sales in R&D?",
    "cloud": "Is Alphabet capital spending growing faster than Cloud revenue?",
    "datacenter": "Is AMD closing the Data Center revenue gap with NVIDIA?",
    "royalties": "How scalable is Arm's licensing and royalty business?",
    "cash": "Who generates the highest free cash flow margin?",
    "pricing": "How much flexibility does NVIDIA have to respond to price pressure?",
    "threat": "Which competitor poses the strongest financially supported threat to NVIDIA?",
    "gaps": "Which competitive conclusions remain unsupported by the evidence?",
}
PAIR = ("NVDA", "AMD")
SCOPE = {
    "margin": PAIR,
    "cloud": ("GOOGL",),
    "datacenter": PAIR,
    "royalties": ("ARM",),
    "pricing": ("NVDA",),
}
PRODUCTS = {"NVDA": "Blackwell", "AMD": "MI350", "GOOGL": "Ironwood", "ARM": "Neoverse"}
# Tool dependencies are also the authorization boundary for model-generated plans.
TOOLS = {
    "growth": "annual anchor",
    "margin": "annual trailing",
    "innovation": "annual",
    "cloud": "annual prior",
    "datacenter": "annual prior",
    "royalties": "annual prior",
    "cash": "annual",
    "pricing": "annual liquidity trailing",
    "threat": "annual prior product",
    "gaps": "annual product",
}


class Strategy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cross_check: Literal["operating_margin", "rd_intensity", "growth", "cash_margin"]
    routes: list[str] = Field(min_length=1, max_length=10)


class State(TypedDict, total=False):
    questions: list[str]
    plan: list[str]
    diagnostic: dict
    cross_check: str
    evidence: Annotated[dict, merge]
    draft: dict
    results: dict


def route(questions, model):
    # Closed research menu. Never silently map arbitrary questions to a different metric.
    by_text = {q.casefold().rstrip("?"): k for k, q in QUESTIONS.items()}
    expected = [by_text.get(q.strip().casefold().rstrip("?")) for q in questions]
    if not expected or None in expected or len(set(expected)) != len(expected):
        raise ValueError("Select distinct supported questions from QUESTIONS")

    def check(proposed):
        choices = proposed["routes"]
        if len(choices) != len(expected):
            return "task_count"
        if set(choices) != set(expected):
            return "missing_or_unauthorized_route"
        return ""

    proposal, diagnostic = plan_with_diagnostics(
        model,
        Strategy,
        "Prioritize the research questions by dependency. Select one distinct route for each "
        "question. Analyze financial measures before competitive interpretations. "
        "Choose a supplemental financial cross_check to compare the challengers. Return only the route IDs in the routes list, once each. No tool names or question text.",
        {"questions": questions, "permitted_route_ids": expected},
        expected,
        check,
    )
    return {
        "plan": proposal["routes"] if proposal else expected,
        "diagnostic": diagnostic,
        "cross_check": proposal["cross_check"] if proposal else "operating_margin",
    }


def needed(plan, name):
    return sorted(
        {item for key in plan if name in SCOPE.get(key, ISSUERS) for item in TOOLS[key].split()}
    )


def fetch(db, name, groups, context):
    """Source-dated inputs. No query text, formulas or values come from the model."""
    data = {}
    statements = {
        "annual": "select * from fiscal where issuer=? order by fy desc limit 1",
        "prior": "select * from fiscal where issuer=? order by fy desc limit 1 offset 1",
        "anchor": "select * from anchors where issuer=?",
        "liquidity": "select * from liquidity where issuer=?",
        "trailing": """select q.* from quarterly q join common_window c using(issuer)
                      where q.issuer=? and q.period_end<=c.period_end order by q.period_end desc limit 4""",
    }
    for group in groups:
        if group == "product":
            r = context.get(name)
            if (
                r
                and PRODUCTS[name].lower() in r["passage"].lower()
                and r["edition"] <= AS_OF.isoformat()
            ):
                data[group] = {k: r[k] for k in ("chunk", "url", "edition")}
                data[group]["product"] = PRODUCTS[name]
            continue
        query = statements[group]
        records = db.execute(
            f"select a.*,s.published as source_date,s.source_type from ({query}) a join sources s using(url)",
            [name],
        )
        fields = [c[0] for c in records.description]
        rows = [dict(zip(fields, row, strict=True)) for row in records.fetchall()]
        if len(rows) != (4 if group == "trailing" else 1) or any(
            r["issuer"] != name or r["source_date"] > AS_OF for r in rows
        ):
            raise ValueError("Incomplete evidence")
        data[group] = rows if group == "trailing" else rows[0]
    return data


def evaluate(key, evidence, cross_check="operating_margin"):
    """Assemble findings from current observations. Refuse incomplete comparisons."""
    names = SCOPE.get(key, ISSUERS)
    groups = TOOLS[key].split()
    refs = []
    for name in names:
        for group in groups:
            entry = evidence.get(name, {}).get(group)
            if not entry:
                return {
                    "status": "withheld",
                    "answer": f"Missing {name} {group} evidence.",
                    "sources": [],
                }
            for row in entry if isinstance(entry, list) else [entry]:
                refs.append(
                    (
                        name,
                        group,
                        str(row.get("period_end", row.get("fy", row.get("edition")))),
                        str(row.get("source_date", row.get("edition"))),
                        row["url"],
                    )
                )
    a = {name: evidence[name]["annual"] for name in names}

    def old(name):
        return evidence[name]["prior"]

    def ttm(name):
        items = evidence[name]["trailing"]
        if len(items) != 4 or len({r["fy"] * 4 + r["q"] for r in items}) != 4:
            raise ValueError("Incomplete trailing period")
        return 100 * sum(r["operating_income"] for r in items) / sum(r["revenue"] for r in items)

    def ranking(values):
        return ", ".join(f"{k} {v:.2f}%" for k, v in sorted(values.items(), key=lambda x: -x[1]))

    def change(name, metric):
        return 100 * (a[name][metric] / old(name)[metric] - 1)

    status = "qualified"
    if key == "growth":
        rates = {}
        for k, row in a.items():
            base = evidence[k]["anchor"]
            if row["fy"] - base["fy"] != 5:
                raise ValueError("Wrong CAGR interval")
            rates[k] = 100 * ((row["revenue"] / base["revenue"]) ** 0.2 - 1)
        answer = "Five-year revenue CAGR, highest first — " + ranking(rates) + "."
    elif key == "margin":
        gap = a["NVDA"]["operating_margin"] - a["AMD"]["operating_margin"]
        answer = (
            f"NVIDIA minus AMD was {gap:+.2f} percentage points in their latest fiscal years "
            f"and {ttm('NVDA') - ttm('AMD'):+.2f} points over nearby trailing periods. "
            "The trailing periods end on different dates."
        )
    elif key == "innovation":
        leader = max(a, key=lambda k: a[k]["research_and_development"])
        answer = (
            "R&D intensity — "
            + ranking({k: v["rd_intensity"] for k, v in a.items()})
            + f". {leader} led absolute spending at ${a[leader]['research_and_development'] / 1000:.2f}B."
        )
    elif key == "cloud":
        spend = change("GOOGL", "capex")
        cloud = change("GOOGL", "segment")
        answer = (
            f"Alphabet purchases grew {spend:.2f}% against {cloud:.2f}% Cloud growth "
            f"({spend - cloud:+.2f} points). Corporate spending cannot isolate TPU investment."
        )
    elif key == "datacenter":
        additions = {k: a[k]["segment"] - old(k)["segment"] for k in names}
        gap = additions["NVDA"] - additions["AMD"]
        answer = (
            f"Reported Data Center revenue gap changed by ${gap / 1000:+.2f}B. "
            f"NVIDIA grew {change('NVDA', 'segment'):.2f}% and AMD {change('AMD', 'segment'):.2f}%. "
            "The platform and segment differ in scope. This does not measure GPU share."
        )
    elif key == "royalties":
        delta = a["ARM"]["operating_margin"] - old("ARM")["operating_margin"]
        answer = (
            f"Royalties grew {change('ARM', 'royalties'):.2f}% and license and other revenue "
            f"{change('ARM', 'licensing'):.2f}%. Operating margin changed {delta:+.2f} points. "
            "One year cannot establish durable operating leverage."
        )
    elif key == "cash":
        answer = (
            "FCF margin proxy — "
            + ranking({k: v["fcf_pct"] for k, v in a.items()})
            + ". NVIDIA purchases include intangibles. AMD uses continuing operating cash flow."
        )
    elif key == "pricing":
        status = "partial"
        answer = (
            f"NVIDIA had ${a['NVDA']['free_cash_flow'] / 1000:.2f}B annual FCF proxy, "
            f"${evidence['NVDA']['liquidity']['net_cash'] / 1000:.2f}B net cash and "
            f"{ttm('NVDA'):.2f}% trailing operating margin. "
            "A sustainable discount requires product costs, prices and elasticity."
        )
    elif key == "threat":
        status = "partial"

        def signal(name):
            row = a[name]
            if cross_check == "growth":
                return change(name, "revenue")
            if cross_check == "cash_margin":
                return 100 * (row["operating_cash_flow"] - row["capex"]) / row["revenue"]
            return row[cross_check]

        supplement = ranking({n: signal(n) for n in names})
        answer = (
            f"AMD {evidence['AMD']['product']['product']} competes directly with NVIDIA "
            f"{evidence['NVDA']['product']['product']}. AMD Data Center grew {change('AMD', 'segment'):.1f}%. "
            f"Alphabet {evidence['GOOGL']['product']['product']} provides an internal alternative "
            f"alongside ${a['GOOGL']['capex'] / 1000:.1f}B of company-wide purchases. "
            f"Arm {evidence['ARM']['product']['product']} enables custom designs. "
            f"Supplemental {cross_check.replace('_', ' ')} (%) - {supplement}. These disclosures cannot rank displacement risk."
        )
    else:
        status = "insufficient"
        available = set.intersection(*(set(r) for r in a.values()))
        absent = [
            field
            for field in (
                "accelerator_units",
                "realized_prices",
                "switching_costs",
                "tpu_unit_cost",
                "workload_performance",
                "accelerator_market_share",
            )
            if field not in available
        ]
        answer = (
            "Unavailable across the four financial extracts and unverified by product announcements — "
            + ", ".join(x.replace("_", " ") for x in absent)
            + ". Missing disclosures are not zero."
        )
    return {"status": status, "answer": answer, "sources": refs}


def build_research(root, context, planner=None):
    model = planner or local("qwen3:4b", Strategy)

    def dispatch(state):
        return [
            Send(name, {"groups": needed(state["plan"], name)})
            for name in ISSUERS
            if needed(state["plan"], name)
        ]

    def worker(name):
        def specialist(payload):
            @tool
            def financial_evidence():
                """Collect only the required financial and product evidence for this issuer."""
                with connect(root) as db:
                    return fetch(db, name, payload["groups"], context)

            return {"evidence": {name: financial_evidence.invoke({})}}

        return specialist

    def verify(s):
        results = {}
        with connect(root) as db:
            fresh = {
                k: fetch(db, k, needed(s["plan"], k), context)
                for k in ISSUERS
                if needed(s["plan"], k)
            }
        for key in s["plan"]:
            expected = evaluate(key, fresh, s["cross_check"])
            if expected != s["draft"][key] or any(
                s["evidence"][k].get(g) != fresh[k].get(g)
                for k in SCOPE.get(key, ISSUERS)
                for g in TOOLS[key].split()
            ):
                expected = {"status": "blocked", "answer": "Source replay failed.", "sources": []}
            results[key] = expected
        return {"results": results}

    graph = StateGraph(State)
    graph.add_node("planner", lambda s: route(s["questions"], model))
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", dispatch, list(ISSUERS))
    for name in ISSUERS:
        graph.add_node(name, worker(name))
        graph.add_edge(name, "executor")
    graph.add_node(
        "executor",
        lambda s: {"draft": {k: evaluate(k, s["evidence"], s["cross_check"]) for k in s["plan"]}},
    )
    graph.add_node("validator", verify)
    graph.add_edge("executor", "validator")
    graph.add_edge("validator", END)
    return graph.compile()


def investigate(root, questions=None, *, planner=None, context=None):
    """Run a single menu question or a batch, with one local trace."""
    if questions is None:
        questions = list(QUESTIONS.values())
    if isinstance(questions, str):
        questions = [questions]
    if context is None:
        context = hybrid(root)
    trace = FinancialTrace()
    with tracing_context(enabled=False):
        state = build_research(root, context, planner).invoke(
            {"questions": questions, "evidence": {}},
            config={"callbacks": [trace], "max_concurrency": 4, "run_name": "competitive_research"},
        )
    spans = trace.export()
    spans[0].update(planner_reason=state["diagnostic"]["reason"], snapshot=SNAPSHOT, paid_api_usd=0)
    return state, spans
