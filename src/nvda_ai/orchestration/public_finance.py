"""Fixed June 2026 filing extracts. No model or network in financial calculations."""

from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256

import duckdb
import numpy as np
from langchain_core.tools import tool
from rank_bm25 import BM25Okapi

from nvda_ai.rag.indexing.vectors import LocalEncoder, build_index
from nvda_ai.rag.retrieval.hybrid import fuse, load_index, rank, terms

from .financial_supervisor import build_team
from .financial_system import build_system

AS_OF = date(2026, 6, 1)
ISSUERS = ("NVDA", "AMD", "GOOGL", "ARM")
HASHES = {
    "archive": "da2eacabab3b690733b288d9820b033fa03982fab73e38a284b863b6617b156a",
    "sources": "a4c367ca2304b3922c551c3ebe01e0fbdfcf5f07833ed613ab5ea3300d339f95",
    "profit": "c4b255d05b346317fdf9133c65fc50972ec32c7661ae5a02f1b4915e6d5fa361",
    "anchors": "801c6df19ba55c82ea59485864ac4e448ac6b07f034aecd69f10ed4565f0da2b",
    "annual": "b701d510d9548ebb05718d5d58faeeb40f00a138d4c7df23495a696192e63f94",
    "quarters": "2fff4cc5c04b06628fe1decb175a0d00db1826246adf00c6124a790f215ef8e0",
    "balance": "1a5fd6472b9b7816d5a682c5450cb6e053a7fe6f56702c2fedd513730a0470e4",
}
SNAPSHOT = sha256("".join(HASHES.values()).encode()).hexdigest()
SQL = """
CREATE VIEW fiscal AS
WITH base AS (
 SELECT issuer, period_end, year(period_end) AS fy, revenue,
 CASE WHEN issuer='GOOGL' THEN revenue-profit_or_cost ELSE profit_or_cost END AS gross_profit,
 rd AS research_and_development, operating_income, net_income, ocf AS operating_cash_flow,
 capex, ocf-capex AS free_cash_flow, segment, royalties, licensing, url
 FROM annual
)
SELECT *, 100*gross_profit/revenue AS gross_margin,
 100*operating_income/revenue AS operating_margin, 100*net_income/revenue AS net_margin,
 100*research_and_development/revenue AS rd_intensity,100*capex/revenue AS capex_pct,
 100*free_cash_flow/revenue AS fcf_pct, operating_cash_flow/nullif(net_income,0) AS conversion,
 100*(revenue/lag(revenue) OVER w -1) AS growth,
 100*(research_and_development/lag(research_and_development) OVER w -1) AS rd_growth,
 100*(capex/lag(capex) OVER w -1) AS capex_growth,
 100*(segment/lag(segment) OVER w -1) AS segment_growth,
 100*(operating_income-lag(operating_income) OVER w)/nullif(revenue-lag(revenue) OVER w,0) AS incremental_margin,
 100*(power(revenue/lag(revenue,3) OVER w,1.0/3)-1) AS cagr3,
 100*(power(revenue/lag(revenue,4) OVER w,1.0/4)-1) AS cagr4
FROM base WINDOW w AS (PARTITION BY issuer ORDER BY period_end);
CREATE VIEW quarterly AS
 SELECT q.*,p.rd AS research_and_development,p.operating_income,p.net_income,s.published
 FROM quarters q JOIN profit p USING(issuer,period_end) JOIN sources s USING(url);
CREATE VIEW profit_check AS
 SELECT a.issuer, year(a.period_end) AS fy,
 sum(q.operating_income)-a.operating_income AS operating_delta,
 sum(q.net_income)-a.net_income AS net_delta, sum(q.research_and_development)-a.rd AS rd_delta
 FROM annual a JOIN quarterly q ON a.issuer=q.issuer AND year(a.period_end)=q.fy
 GROUP BY a.issuer,a.period_end,a.operating_income,a.net_income,a.rd;
CREATE VIEW profit_windows AS
 SELECT issuer,period_end,sum(operating_income) OVER w AS ttm_operating_income,
 sum(net_income) OVER w AS ttm_net_income,sum(research_and_development) OVER w AS ttm_rd,
 100*sum(operating_income) OVER w/sum(revenue) OVER w AS ttm_operating_margin
 FROM quarterly WINDOW w AS (PARTITION BY issuer ORDER BY period_end ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)
 QUALIFY count(*) OVER w=4;
CREATE VIEW rolling AS
SELECT *, 100*(revenue/lag(revenue) OVER qw -1) AS qoq,
 100*(revenue/lag(revenue,4) OVER qw -1) AS yoy,
 CASE WHEN count(*) OVER k=4 AND max(fy*4+q) OVER k-min(fy*4+q) OVER k=3
 THEN sum(revenue) OVER k END AS ttm
FROM quarters WINDOW qw AS (PARTITION BY issuer ORDER BY period_end),
 k AS (PARTITION BY issuer ORDER BY period_end ROWS BETWEEN 3 PRECEDING AND CURRENT ROW);
CREATE VIEW reconciliation AS
SELECT f.issuer,f.fy,f.revenue AS annual_revenue,count(q.q) AS n,
 sum(q.revenue) AS quarter_sum, sum(q.revenue)-f.revenue AS delta
FROM fiscal f JOIN quarters q USING(issuer,fy) GROUP BY f.issuer,f.fy,f.revenue;
CREATE VIEW common_window AS
SELECT *, period_end-DATE '2026-03-31' AS offset_days FROM rolling
WHERE abs(period_end-DATE '2026-03-31')<=31 AND ttm IS NOT NULL;
CREATE VIEW liquidity AS
SELECT *,cash+liquid_investments-current_debt-long_debt AS net_cash FROM balance;
"""


def verify_periods(db):
    invalid = db.sql("""WITH numbered AS
     (SELECT *, fy*4+q AS slot,lag(fy*4+q) OVER seq AS prev,
      period_end-lag(period_end) OVER seq AS days FROM quarterly
      WINDOW seq AS (PARTITION BY issuer ORDER BY period_end))
     SELECT count(*) FROM numbered WHERE q NOT BETWEEN 1 AND 4 OR slot-prev<>1
       OR days NOT BETWEEN 80 AND 101 OR published<period_end""").fetchone()[0]
    if invalid or db.sql("select count(*) from quarterly").fetchone()[0] != 51:
        raise ValueError("Invalid quarterly sequence or dates")
    if db.execute(
        """SELECT count(*) FROM sources WHERE published IS NULL OR published>?""", [AS_OF]
    ).fetchone()[0]:
        raise ValueError("Unavailable source at cutoff")
    if db.sql("""select count(*) from (select url from annual union select url from anchors
        union select url from balance union select url from quarters) u anti join sources using(url)""").fetchone()[
        0
    ]:
        raise ValueError("Missing source metadata")
    if (
        db.sql("""select count(*) from profit_check where greatest(abs(operating_delta),
                  abs(rd_delta),abs(net_delta))<=1""").fetchone()[0]
        != 12
    ):
        raise ValueError("Profit reconciliation outside rounding tolerance")


def crosscheck_pdfs(root, db):
    """Cross-check revenue against local issuer PDF pages when available."""
    import re

    from pypdf import PdfReader

    records = []
    for name, end, kind, page, pin, url in db.sql("select * from archive").fetchall():
        path = root / "data/raw/04" / url.split("/")[-1]
        record = {"issuer": name, "through": end, "page": page, "url": url, "matched": 0}
        records.append(record)
        if not path.exists():
            record["status"] = "missing"
            continue
        if sha256(path.read_bytes()).hexdigest() != pin:
            raise ValueError("Modified PDF")
        body = PdfReader(path).pages[page - 1].extract_text()
        table = "annual" if kind == "year" else "quarters"
        n = 8 if kind == "trend" else 1
        amounts = db.execute(
            f"select revenue from {table} where issuer=? and period_end<=? order by period_end desc limit ?",
            [name, end, n],
        ).fetchall()
        lines = [
            line for line in body.splitlines() if re.search("revenue|total", line, re.IGNORECASE)
        ]
        if len(amounts) != n or not any(
            all(f"{x:,}" in line for (x,) in amounts) for line in lines
        ):
            raise ValueError(f"{name} PDF cross-check failed")
        record.update(status="matched", matched=n)
    return records


def connect(root):
    """Create a request-local in-memory DuckDB from pinned, portable CSV extracts."""
    db = duckdb.connect(config={"threads": 1})
    try:
        for table, pin in HASHES.items():
            path = root / "data/public04" / f"{table}.csv"
            if sha256(path.read_text(encoding="utf-8").strip().encode()).hexdigest() != pin:
                raise ValueError(f"Changed public snapshot: {table}")
            db.execute(f"CREATE TABLE {table} AS SELECT * FROM read_csv_auto(?)", [str(path)])
        for statement in SQL.split(";"):
            if statement.strip():
                db.execute(statement)
        verify_periods(db)
        if (
            db.execute("SELECT count(*) FROM reconciliation WHERE n=4 AND delta=0").fetchone()[0]
            != 12
        ):
            raise ValueError("Quarterly reconciliation failed")
        if db.execute("SELECT count(distinct issuer) FROM common_window").fetchone()[0] != 4:
            raise ValueError("Incomplete March comparison window")
        return db
    except Exception:
        db.close()
        raise


def hybrid(root):
    """Return the top issuer-specific product context, never a financial input."""
    encoder = LocalEncoder(root)
    folder, _ = build_index(root, "public", AS_OF, encoder=encoder)
    rows, vectors = load_index(folder)
    queries = {
        "NVDA": "Blackwell GPU accelerated computing",
        "AMD": "Instinct MI350 rack AI infrastructure",
        "GOOGL": "Ironwood TPU inference",
        "ARM": "Neoverse compute subsystems cloud",
    }
    context = {}
    for name, query in queries.items():
        indices = [i for i, r in enumerate(rows) if r["metadata"]["ticker"] == name]
        words = BM25Okapi([terms(rows[i]["text"]) for i in indices])
        lexical = rank(dict(zip(indices, words.get_scores(terms(query)), strict=True)))
        scores = vectors[indices] @ np.asarray(encoder.encode([query])[0])
        dense = rank(dict(zip(indices, scores, strict=True)))
        winner = rank(fuse(lexical, dense))[0]
        r = rows[winner]
        context[name] = {
            "passage": r["text"],
            "edition": r["metadata"]["edition"],
            "topic": query,
            "url": r["metadata"]["url"],
            "chunk": r["id"],
            "dense": dense.index(winner) + 1 if winner in dense else None,
            "bm25": lexical.index(winner) + 1 if winner in lexical else None,
        }
    return context


METRICS = {
    "revenue",
    "gross_profit",
    "operating_income",
    "research_and_development",
    "capex",
    "net_income",
    "operating_cash_flow",
    "free_cash_flow",
    "gross_margin",
    "operating_margin",
    "rd_intensity",
}
NOTES = {
    "NVDA": "Investment includes intangible purchases.",
    "AMD": "Cash flow uses continuing operations. FY2025 consolidated net income includes discontinued operations.",
    "GOOGL": "Consolidated activity includes advertising. Cloud revenue does not measure TPU sales.",
    "ARM": "Licensing and royalty revenue have different economics from chip sales.",
}


def read_report(root, job):
    if job.cutoff != AS_OF:
        raise ValueError("This public snapshot supports June 1, 2026 only")
    name, scope = job.issuer, job.scope
    rows = []
    notes = ["Fiscal periods follow the issuer calendar.", NOTES[name]]
    with connect(root) as db:
        for metric in scope.metrics:
            if metric not in METRICS or scope.count != 1 or scope.cadence:
                continue
            if scope.period.startswith("Q"):
                if metric not in {
                    "revenue",
                    "operating_income",
                    "net_income",
                    "research_and_development",
                }:
                    continue
                fy, q = int(scope.period[-4:]), int(scope.period[1])
                batch = db.execute(
                    f"""SELECT period_end,{metric},url FROM quarterly
                    WHERE issuer=? AND fy*4+q BETWEEN ? AND ? ORDER BY period_end""",
                    [name, fy * 4 + q - (3 if scope.ttm else 0), fy * 4 + q],
                ).fetchall()
                if len(batch) != (4 if scope.ttm else 1):
                    continue
            else:
                batch = db.execute(
                    f"SELECT period_end,{metric},url FROM fiscal WHERE issuer=? AND fy=?",
                    [name, int(scope.period[-4:])],
                ).fetchall()
            if not batch:
                continue
            value = sum(Decimal(str(b[1])) for b in batch)
            percent = metric in {"gross_margin", "operating_margin", "rd_intensity"}
            value = value.quantize(Decimal("0.01")) if percent else value * 1_000_000
            end = batch[-1][0]
            first = batch[0][0]
            prior = db.execute(
                "SELECT max(period_end) FROM "
                + ("quarters" if scope.period.startswith("Q") else "annual")
                + " WHERE issuer=? AND period_end<?",
                [name, first],
            ).fetchone()[0]
            start = prior + timedelta(days=1) if prior else None
            label = ("TTM ending " if scope.ttm else "") + scope.period + f" (end {end})"
            refs = [
                {
                    "ticker": name,
                    "period_end": d,
                    "filed": db.execute(
                        "select published from sources where url=?", [u]
                    ).fetchone()[0],
                    "source_url": u,
                    "accession": u.split("/")[-2] if "sec.gov/" in u else u.split("/")[-1],
                    "role": "input",
                    "accounting_basis": "US GAAP",
                }
                for d, _, u in batch
            ]
            rows.append(
                {
                    "issuer": name,
                    "metric": metric,
                    "value": value,
                    "unit": "%" if percent else "USD",
                    "start": start,
                    "end": end,
                    "period": label,
                    "scope": "consolidated",
                    "basis": "US GAAP" if start else name,
                    "snapshot": SNAPSHOT,
                    "formula_version": "public04-v1",
                    "decision": "qualified",
                    "reason": "curated public extract",
                    "citations": refs,
                }
            )
    status = (
        "supported" if len(rows) == len(scope.metrics) else "partial" if rows else "insufficient"
    )
    return {"status": status, "rows": rows}, notes


def build_public(
    root, *, context=None, supervisor=None, planner=None, writer=None, grounded_router=False
):
    sources = hybrid(root) if context is None else context

    def worker(name):
        def run(job):
            if job.issuer != name:
                raise ValueError("Issuer mismatch")

            @tool
            def read_public_financials():
                """Read a scope-bound public filing extract and its product context."""
                report, _ = read_report(root, job)
                return {
                    "report": report,
                    "context": sources.get(name),
                    "calls": ["read_public_financials"],
                }

            return read_public_financials.invoke({})

        return run

    team = build_team(
        root,
        supervisor=supervisor,
        workers={n: worker(n) for n in ISSUERS},
        grounded_router=grounded_router,
        mode="PUBLIC04",
    )
    return build_system(
        root,
        team=team,
        planner=planner,
        writer=writer,
        public_replay=lambda job: read_report(root, job),
    )
