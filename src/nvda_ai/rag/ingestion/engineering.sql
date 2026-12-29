-- Recover a company's fiscal boundaries from its own annual observations.
CREATE VIEW fiscal_calendar AS
SELECT DISTINCT ticker, period_start AS fy_start, period_end AS fy_end,
       year(period_end) AS fiscal_end_year
FROM latest_facts WHERE kind='annual';

CREATE VIEW reported_quarters AS
SELECT f.*, c.fy_start, c.fy_end,
       CASE WHEN f.period_start=c.fy_start THEN 1
            WHEN f.period_end=c.fy_end THEN 4
            WHEN f.period_start-c.fy_start BETWEEN 75 AND 105 THEN 2
            WHEN c.fy_end-f.period_end BETWEEN 75 AND 105 THEN 3 END AS fiscal_q,
       date_trunc('quarter', f.period_end)::DATE AS calendar_bucket
FROM latest_facts f LEFT JOIN fiscal_calendar c
  ON c.ticker=f.ticker AND f.period_start >= c.fy_start AND f.period_end <= c.fy_end
WHERE f.kind='quarter';

-- Require an exact, uninterrupted chain, common reporting tag and common unit.
-- A calendar bucket by itself is insufficient to justify combining amounts.
CREATE VIEW reconciliation AS
WITH chain AS (
 SELECT a.ticker, a.metric, a.unit, a.tag, a.period_start AS fy_start, a.period_end AS fy_end,
        a.amount AS annual_amount, q3.period_end + 1 AS q4_start,
        a.amount - q1.amount - q2.amount - q3.amount AS residual,
        greatest(a.filed,q1.filed,q2.filed,q3.filed) AS available_on,
        [a.accession,q1.accession,q2.accession,q3.accession] AS input_accessions
 FROM latest_facts a
 JOIN latest_facts q1 USING(ticker,metric,unit,tag)
 JOIN latest_facts q2 USING(ticker,metric,unit,tag)
 JOIN latest_facts q3 USING(ticker,metric,unit,tag)
 WHERE a.kind='annual' AND a.metric <> 'inventory'
   AND q1.kind='quarter' AND q2.kind='quarter' AND q3.kind='quarter'
   AND q1.period_start=a.period_start AND q2.period_start=q1.period_end+1
   AND q3.period_start=q2.period_end+1 AND a.period_end-q3.period_end BETWEEN 75 AND 105
 QUALIFY count(*) OVER (PARTITION BY a.ticker,a.metric,a.period_end)=1
)
SELECT c.*, q.amount AS reported_q4, q.accession AS q4_accession,
       q.amount-c.residual AS difference,
       CASE WHEN q.amount IS NULL THEN 'derive'
            WHEN q.period_start<>c.q4_start OR q.tag<>c.tag OR q.unit<>c.unit THEN 'review basis'
            WHEN q.amount=c.residual THEN 'balanced' ELSE 'review difference' END AS status
FROM chain c LEFT JOIN latest_facts q ON q.ticker=c.ticker AND q.metric=c.metric
 AND q.kind='quarter' AND q.period_end=c.fy_end;

CREATE VIEW derived_facts AS
SELECT ticker,metric,unit,q4_start AS period_start,fy_end AS period_end,
       residual AS amount, available_on, input_accessions,
       'FY minus Q1, Q2 and Q3' AS formula
FROM reconciliation WHERE status='derive';

CREATE VIEW quarterly_financials AS
SELECT ticker,metric,period_start,period_end,amount,unit,filed AS available_on,
       'reported' AS basis, [accession] AS input_accessions
FROM reported_quarters
UNION ALL
SELECT ticker,metric,period_start,period_end,amount,unit,available_on,'derived',input_accessions
FROM derived_facts;

CREATE VIEW trailing_twelve_months AS
WITH series AS (
 SELECT q.*, lag(period_end) OVER w AS previous_end,
        EXISTS (SELECT 1 FROM reconciliation r WHERE r.ticker=q.ticker AND r.metric=q.metric
                AND r.fy_end=q.period_end AND r.status LIKE 'review%') AS needs_review
 FROM quarterly_financials q
 WINDOW w AS (PARTITION BY ticker,metric,unit ORDER BY period_end,period_start)
)
SELECT ticker,metric,unit,min(period_start) OVER w AS period_start,period_end,
       sum(amount) OVER w AS amount, max(available_on) OVER w AS available_on,
       count(*) FILTER (WHERE basis='derived') OVER w AS derived_quarters,
       bool_or(needs_review) OVER w AS needs_review
FROM series
WINDOW w AS (PARTITION BY ticker,metric,unit ORDER BY period_end,period_start
             ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
       links AS (PARTITION BY ticker,metric,unit ORDER BY period_end,period_start
                 ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
QUALIFY count(*) OVER w=4 AND count(*) FILTER (WHERE previous_end+1=period_start) OVER links=3;

CREATE VIEW metric_coverage AS
WITH observed AS (
 SELECT ticker,metric,kind,period_end,'reported' AS basis FROM latest_facts
 UNION ALL SELECT ticker,metric,'quarter',period_end,'derived' FROM derived_facts
)
SELECT i.ticker,m.metric,m.kind,m.target,
 count(DISTINCT o.period_end) FILTER (WHERE o.basis='reported') AS reported,
 count(DISTINCT o.period_end) FILTER (WHERE o.basis='derived') AS derived,
 CASE WHEN m.target IS NOT NULL THEN greatest(m.target-count(DISTINCT o.period_end),0) END AS shortfall
FROM issuers i CROSS JOIN metric_targets m
LEFT JOIN observed o ON i.ticker=o.ticker AND m.metric=o.metric AND m.kind=o.kind
GROUP BY i.ticker,m.metric,m.kind,m.target;

CREATE VIEW financial_ratios AS
SELECT r.ticker,r.period_start,r.period_end,
       100*d.amount/nullif(r.amount,0) AS rd_percent,
       100*g.amount/nullif(r.amount,0) AS gross_margin_percent
FROM quarterly_financials r
LEFT JOIN (SELECT * FROM quarterly_financials WHERE metric='research_and_development') d USING(ticker,period_start,period_end,unit)
LEFT JOIN quarterly_financials g ON g.ticker=r.ticker AND g.period_start=r.period_start
 AND g.period_end=r.period_end AND g.unit=r.unit AND g.metric='gross_profit'
WHERE r.metric='revenue';
