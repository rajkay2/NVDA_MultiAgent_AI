"""Local executive brief for MAMR (Multi Agent Market Researcher)."""

import csv
import io
from html import escape
from pathlib import Path

import pypdfium2 as pdfium
import streamlit as st
from financial_analysis import show_financial_analysis

root = Path(__file__).resolve().parents[1]
base = root / "reports/executive_summaries/Project3_Executive_Brief"
pdf = base.with_suffix(".pdf")
doc = base.with_suffix(".docx")
st.set_page_config(page_title="MAMR | Financial research", layout="centered")
st.html("""<style>
.block-container{max-width:950px;padding-top:3.6rem}
.kicker{color:#10887c;font:700 .78rem/1.5 sans-serif;letter-spacing:.13em}
.fin{width:100%;border-collapse:collapse;font-size:.96rem;font-variant-numeric:tabular-nums}
.fin td,.fin th{padding:12px 8px;text-align:right;border-bottom:1px solid #8999a844}
.fin td:first-child,.fin th:first-child{text-align:left}
.fin th{font-weight:600;font-size:.85rem}.fin a{color:inherit;font-weight:600}
.fin .bar{display:inline-block;height:9px;border-radius:2px;margin-right:10px}
.fin tr:first-child td{background:#0d948810}
@media(max-width:600px){.fin .bar{display:none}.fin td,.fin th{padding:8px 3px;font-size:.78rem}}
</style><div class="kicker">MAMR &nbsp; / &nbsp; EXECUTIVE BRIEF &nbsp; / &nbsp; 29 DEC 2026</div>""")
st.title("NVIDIA’s competitive position in the AI Economy")


def show_brief():
    if not pdf.exists() or not doc.exists():
        st.error("Restore both brief files under reports/executive_summaries.")
        st.stop()
    view = st.segmented_control(
        "View",
        ["Summary", "Page 1 · Findings", "Page 2 · System and next steps"],
        default="Summary",
        label_visibility="collapsed",
    )

    @st.cache_data(show_spinner=False)
    def preview(content, index):
        with pdfium.PdfDocument(content) as document:
            if len(document) != 2:
                raise ValueError("Expected a two-page brief")
            page = document[index]
            stream = io.BytesIO()
            page.render(scale=2).to_pil().save(stream, format="PNG")
            return stream.getvalue()

    if view and view.startswith("Page"):
        st.image(preview(pdf.read_bytes(), 0 if view.startswith("Page 1") else 1), width="stretch")
    else:
        st.markdown(
            "NVIDIA [filed its quarterly report late](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000095/q3fy27nt10-q.htm) "
            "and disclosed [material weaknesses](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000101/nvda-20261025.htm) in financial reporting controls. "
            "[Reuters](https://www.investing.com/news/stock-market-news/nvidias-grip-on-ai-market-loosens-as-huangs-troubles-persist-5106307) reported that some NVIDIA customers are now more willing to consider rival chips."
        )
        st.markdown(
            "We designed a multi-agent market researcher (MAMR) system for competitor analysis. It assesses whether AMD accelerators, Google processors and Arm-based designs could "
            "**take market share from NVIDIA, expand the total addressable market for AI computing, or both.**"
        )
        st.caption(
            "Market context updated December 29, 2026. Notebook 04 financial data through June 1, 2026."
        )
        for col, (name, value) in zip(
            st.columns(3),
            [
                ("Data Center gap increase", "$74.5B"),
                ("Operating margin lead over AMD", "49.72 pp"),
                ("NVIDIA free cash flow proxy", "$96.68B"),
            ],
            strict=True,
        ):
            col.metric(name, value, border=True)
        st.subheader("Financial position by issuer")
        with (root / "data/public04/annual.csv").open(encoding="utf-8-sig") as f:
            groups = {}
            for row in csv.DictReader(f):
                groups.setdefault(row["issuer"], []).append(row)
        body = ""
        for ticker in ["NVDA", "AMD", "GOOGL", "ARM"]:
            prior, current = sorted(groups[ticker], key=lambda row: row["period_end"])[-2:]
            revenue = int(current["revenue"])
            growth = (revenue / int(prior["revenue"]) - 1) * 100
            margin = int(current["operating_income"]) / revenue * 100
            color = "#0c8979" if ticker == "NVDA" else "#6488a8"
            body += f"""<tr><td><a target="_blank" rel="noopener" href="{escape(current["url"])}">{ticker}</a></td>
                <td>{current["period_end"]}</td><td>&#36;{revenue / 1000:.2f}B</td><td>{growth:.1f}%</td>
                <td><span class="bar" style="width:{margin * 1.3:.1f}px;background:{color}"></span>{margin:.1f}%</td></tr>"""
        st.html(f"""<table class="fin"><thead><tr><th>Issuer</th><th>Year end</th><th>Revenue</th>
                <th>Growth YoY</th><th>Operating margin</th></tr></thead><tbody>{body}</tbody></table>""")
        st.caption(
            "Select a ticker to open its annual filing. Fiscal dates differ. Consolidated revenues do not measure accelerator market share."
        )
        st.subheader("Where competition matters")
        st.markdown(
            "**AMD** competes for accelerator purchases. Its Data Center revenue grew 32.2% against NVIDIA’s 68.2%. The two categories cover different products."
        )
        st.markdown(
            "**Alphabet** can shift workloads to internal processors. Its 74.1% increase in capital spending covers the entire company."
        )
        st.markdown(
            "**Arm** enables custom chip designs. Royalties rose 20.5%, while operating margin fell 2.45 percentage points."
        )
        st.subheader("Conclusion on market share and growth")
        st.html("""
            <style>
              table.impact :is(th,td){text-align:left}
              table.impact thead{background:#6488a822}
              table.impact tbody tr:first-child td{background:transparent}
              table.impact tbody tr:nth-child(even){background:#6488a80d}
            </style>
            <table class="fin impact" aria-label="Competitive impact">
                <thead><tr><th scope="col">Competitor</th><th scope="col">Expected competitive impact</th></tr></thead>
                <tbody>
                    <tr><th scope="row">AMD</th><td>Primarily capture NVIDIA market share</td></tr>
                    <tr><th scope="row">GOOGL</th><td>Both capture market share and expand TAM</td></tr>
                    <tr><th scope="row">ARM</th><td>Primarily expand TAM through custom silicon</td></tr>
                </tbody>
            </table>
        """)
        st.markdown(
            "**Both outcomes are plausible.** NVIDIA could lose share while sales grow. "
            "Its widening Data Center revenue lead shows why competitor growth alone cannot establish a loss of share."
        )
        st.markdown(
            "**AMD** could win accelerator orders from NVIDIA where savings outweigh migration costs. "
            "**Alphabet (GOOGL)** could replace some NVIDIA GPUs with Google TPUs and make new AI workloads affordable. "
            "**Arm (ARM)** has the clearest opportunity to expand its reach through custom chips. "
            "These can expand the market by enabling new uses, though some designs could displace NVIDIA hardware."
        )
        st.caption(
            "The disclosures do not quantify shifts in accelerator share or growth in the total addressable market (TAM)."
        )
        st.subheader("Technology")
        st.write(
            "MAMR combines local language models, parallel research agents and hybrid search "
            "with financial calculations that can be checked against the original filings."
        )
        st.markdown("""
| Technology | Role in MAMR |
|---|---|
| **LangGraph** | Coordinates specialist agents, runs tasks in parallel and routes results for review. |
| **LangChain** | Connects agents to models and tools and supports structured responses. |
| **LangSmith** | Records local execution traces for timing and diagnostics. |
| **Ollama** | Runs language models locally. |
| **Qwen3 4B / 8B** | The 4B model plans research. The 8B model selects verified sentences for the revenue report. |
| **ChromaDB** | Stores document embeddings for semantic search. |
| **BM25 / RRF** | BM25 ranks keyword matches. Reciprocal rank fusion combines keyword and semantic rankings. |
| **DuckDB** | Queries financial data and reconciles quarterly and annual figures. |
| **Exa** | Finds public filings, company announcements and market research sources. |
| **Pydantic** | Checks structured model outputs against the expected schema. |
| **Python** | Implements financial calculations, validation rules and fallbacks. |
| **Streamlit** | Displays the brief, interactive charts, supporting evidence and architecture diagrams. |
""")
        st.markdown(
            "**Key agentic AI patterns** include supervisor–specialist coordination, "
            "planner–executor workflows, parallel execution, tool calling, hybrid retrieval-augmented "
            "generation (RAG), evidence validation and deterministic fallback."
        )
        with st.expander("Architecture, assumptions and next steps"):
            st.write(
                "MAMR (Multi Agent Market Researcher) uses LangGraph to dispatch four company specialists. DuckDB calculates the figures, while ChromaDB and BM25 retrieve product context. Local Qwen3 models run through Ollama. LangSmith records the steps locally."
            )
            st.write(
                "Seven qualified answers, two partial answers and one evidence gap. The ten-question analysis uses five fiscal years per issuer and 51 quarterly observations across the companies."
            )
            st.write(
                "Compare AMD and NVIDIA on the same workload, including migration costs and delivery capacity. Archive AMD and Arm originals and add quarterly cash flows."
            )
    st.divider()
    a, b = st.columns(2)
    a.download_button(
        "Download two-page PDF",
        pdf.read_bytes(),
        "MAMR_Executive_Brief.pdf",
        "application/pdf",
        type="primary",
        width="stretch",
    )
    b.download_button(
        "Download editable Word brief",
        doc.read_bytes(),
        "MAMR_Executive_Brief.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        width="stretch",
    )


def diagram_label(path):
    parts = path.stem.split("_")
    code = parts.pop(0)
    if parts and parts[0] in ("3C", "2"):
        code += "." + parts.pop(0)
    return code + " — " + " ".join(parts)


def show_architecture():
    files = sorted((root / "systemdesign").glob("*.mmd"))
    if not files:
        st.info("No Mermaid diagrams found in systemdesign.")
        return
    selected = st.selectbox(
        "Architecture diagram",
        files,
        index=next((i for i, p in enumerate(files) if p.name.startswith("04_")), 0),
        format_func=diagram_label,
        key="architecture_file",
    )
    try:
        original = selected.read_bytes()
        source = original.decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        st.error(f"Cannot read {selected.name}. {exc}")
        return
    if not source.strip():
        st.warning("This diagram is empty.")
        return
    # Replace LangGraph HTML labels with readable text for strict Mermaid rendering.
    display = source.replace("<p>__start__</p>", "Start").replace("<p>__end__</p>", "End")
    display = display.replace("&nbsp;", " ")
    if "tools<hr/>" in display:
        display = "\n".join(
            '    tools("Financial tools")' if "tools<hr/>" in line else line
            for line in display.splitlines()
        )
        st.caption(
            "Tools cover financial metrics, history, growth, ratios, trailing totals and verification."
        )
    st.mermaid_chart(display, alt=diagram_label(selected))
    st.download_button(
        "Download Mermaid source", original, selected.name, "text/plain", key="diagram_download"
    )
    with st.expander("View Mermaid source"):
        st.code(source, language="mermaid")


brief_tab, financial_tab, architecture_tab = st.tabs(
    ["Executive brief", "Financial Analysis", "Architecture"], key="brief_tabs", on_change="rerun"
)
if brief_tab.open:
    with brief_tab:
        show_brief()
if financial_tab.open:
    with financial_tab:
        show_financial_analysis()
if architecture_tab.open:
    with architecture_tab:
        show_architecture()
