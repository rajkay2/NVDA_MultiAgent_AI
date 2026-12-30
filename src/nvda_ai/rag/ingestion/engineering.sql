-- A projected calendar may label a quarter. Only actual dates establish continuity.
CREATE VIEW fiscal_calendar AS
SELECT DISTINCT ticker,fy_start,fy_end,year(fy_end) AS fiscal_end_year,
       fiscal_label,calendar_source FROM fiscal_periods;

CREATE VIEW mapped_facts AS
SELECT f.*,m.accounting_basis,m.additive
FROM latest_facts f LEFT JOIN tag_map m USING(metric,tag);

CREATE VIEW reported_quarters AS
SELECT f.*,p.fy_start,p.fy_end,p.fiscal_q,p.fiscal_label,p.calendar_source,
       p.expected_end,date_trunc('quarter',f.period_end)::DATE AS calendar_bucket,
       count(*) OVER (PARTITION BY f.ticker,f.metric,p.fy_end,p.fiscal_q) AS matches
FROM mapped_facts f LEFT JOIN fiscal_periods p
 ON f.ticker=p.ticker AND abs(f.period_end-p.expected_end)<=
    CASE WHEN p.calendar_source='reference' THEN 0 ELSE 14 END
WHERE f.kind='quarter';

-- Anchor on the annual observation. A failed join must remain visible.
CREATE VIEW reconciliation AS
WITH inputs AS (
 SELECT a.ticker,a.metric,a.unit,a.tag,a.accounting_basis,a.period_start AS fy_start,
        a.period_end AS fy_end,a.amount AS annual_amount,q3.period_end+1 AS q4_start,
        a.amount-q1.amount-q2.amount-q3.amount AS candidate,
        q4.amount AS reported_q4,q4.accession AS q4_accession,
        greatest(a.filed,q1.filed,q2.filed,q3.filed) AS available_on,
        greatest(a.filed,q1.filed,q2.filed,q3.filed,q4.filed) AS validation_available_on,
        [a.accession,q1.accession,q2.accession,q3.accession] AS input_accessions,
        greatest(t.absolute_usd,abs(a.amount)*t.relative) AS tolerance,
        CASE
          WHEN greatest(q1.matches,q2.matches,q3.matches,q4.matches)>1 OR
               count(*) OVER (PARTITION BY a.ticker,a.metric,a.period_end)>1
               THEN 'ambiguous periods'
          WHEN a.amount IS NULL OR q1.amount IS NULL OR q2.amount IS NULL OR q3.amount IS NULL
               THEN 'missing annual or Q1-Q3 input'
          WHEN a.additive IS NOT TRUE OR a.accounting_basis IS NULL
            OR q1.accounting_basis IS DISTINCT FROM a.accounting_basis
            OR q2.accounting_basis IS DISTINCT FROM a.accounting_basis
            OR q3.accounting_basis IS DISTINCT FROM a.accounting_basis
            OR q1.unit<>a.unit OR q2.unit<>a.unit OR q3.unit<>a.unit
               THEN 'incompatible basis'
          WHEN q1.period_start<>a.period_start OR q2.period_start<>q1.period_end+1
            OR q3.period_start<>q2.period_end+1 OR a.period_end-q3.period_end NOT BETWEEN 75 AND 105
               THEN 'nonconsecutive dates'
          WHEN q4.period_end IS NOT NULL AND (q4.period_start<>q3.period_end+1
            OR q4.period_end<>a.period_end OR q4.unit<>a.unit OR q4.amount IS NULL
            OR q4.accounting_basis IS DISTINCT FROM a.accounting_basis)
               THEN 'incompatible Q4'
          WHEN q4.period_end IS NULL AND EXISTS (
            SELECT 1 FROM reported_quarters u WHERE u.ticker=a.ticker AND u.metric=a.metric
            AND u.period_end>q3.period_end AND u.period_start<=a.period_end)
               THEN 'unmapped Q4'
        END AS issue
 FROM mapped_facts a CROSS JOIN tolerances t
 LEFT JOIN reported_quarters q1 ON q1.ticker=a.ticker AND q1.metric=a.metric
       AND q1.fy_end=a.period_end AND q1.fiscal_q=1
 LEFT JOIN reported_quarters q2 ON q2.ticker=a.ticker AND q2.metric=a.metric
       AND q2.fy_end=a.period_end AND q2.fiscal_q=2
 LEFT JOIN reported_quarters q3 ON q3.ticker=a.ticker AND q3.metric=a.metric
       AND q3.fy_end=a.period_end AND q3.fiscal_q=3
 LEFT JOIN reported_quarters q4 ON q4.ticker=a.ticker AND q4.metric=a.metric
       AND q4.fy_end=a.period_end AND q4.fiscal_q=4
 WHERE a.kind='annual' AND a.metric<>'inventory'
 QUALIFY row_number() OVER (PARTITION BY a.ticker,a.metric,a.period_end ORDER BY a.accession)=1
), classified AS (
 SELECT * EXCLUDE(candidate),
        CASE WHEN issue IS NULL THEN candidate END AS residual,
        CASE WHEN issue IS NULL THEN reported_q4-candidate END AS difference,
        CASE WHEN issue LIKE 'missing%' THEN 'INCOMPLETE'
             WHEN issue IS NOT NULL THEN 'UNVERIFIED'
             WHEN reported_q4 IS NULL THEN 'DERIVED'
             WHEN abs(reported_q4-candidate)<=tolerance THEN 'VERIFIED'
             ELSE 'CONFLICT' END AS status
 FROM inputs
)
SELECT *,status IN ('INCOMPLETE','UNVERIFIED','CONFLICT') AS needs_review FROM classified;

CREATE VIEW derived_facts AS
SELECT ticker,metric,unit,q4_start AS period_start,fy_end AS period_end,
       residual AS amount, available_on, input_accessions, accounting_basis,
       'FY minus Q1, Q2 and Q3' AS formula,status,validation_available_on
FROM reconciliation WHERE status='DERIVED';

CREATE VIEW quarterly_financials AS
SELECT q.ticker,q.metric,q.period_start,q.period_end,q.amount,q.unit,q.filed AS available_on,
       'reported' AS basis,[q.accession] AS input_accessions,q.accounting_basis,
       CASE WHEN q.matches<>1 OR q.fiscal_q IS NULL OR q.accounting_basis IS NULL
                   OR q.additive IS NOT TRUE THEN 'UNVERIFIED'
            WHEN q.fiscal_q=4 AND r.status IS NULL THEN 'UNVERIFIED'
            WHEN r.status='DERIVED' THEN 'REPORTED'
            ELSE coalesce(r.status,'REPORTED') END AS status,
       r.validation_available_on
FROM reported_quarters q LEFT JOIN reconciliation r
 ON r.ticker=q.ticker AND r.metric=q.metric AND r.fy_end=q.fy_end
UNION ALL
SELECT ticker,metric,period_start,period_end,amount,unit,available_on,'derived',
       input_accessions,accounting_basis,status,validation_available_on
FROM derived_facts;

CREATE VIEW trailing_twelve_months AS
WITH series AS (
 SELECT *,lag(period_end) OVER (PARTITION BY ticker,metric ORDER BY period_end,period_start) AS previous_end
 FROM quarterly_financials
), rolling AS (
 SELECT ticker,metric,unit,min(period_start) OVER w AS period_start,period_end,
       sum(amount) OVER w AS total,max(available_on) OVER w AS available_on,
       max(greatest(available_on,validation_available_on)) OVER w AS validation_available_on,
       count(*) FILTER (WHERE basis='derived') OVER w AS derived_quarters,
       CASE WHEN count(DISTINCT accounting_basis) OVER w<>1 OR count(accounting_basis) OVER w<>4
                      OR count(DISTINCT unit) OVER w<>1 THEN 'UNVERIFIED'
            WHEN bool_or(status='CONFLICT') OVER w THEN 'CONFLICT'
            WHEN bool_or(status='UNVERIFIED') OVER w THEN 'UNVERIFIED'
            WHEN bool_or(status='INCOMPLETE') OVER w OR count(amount) OVER w<>4 THEN 'INCOMPLETE'
            WHEN bool_or(status='DERIVED') OVER w THEN 'DERIVED'
            WHEN bool_and(status='VERIFIED') OVER w THEN 'VERIFIED'
            ELSE 'REPORTED' END AS status
 FROM series
 WINDOW w AS (PARTITION BY ticker,metric ORDER BY period_end,period_start
             ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),
        links AS (PARTITION BY ticker,metric ORDER BY period_end,period_start
             ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
 QUALIFY count(*) OVER w=4 AND count(*) FILTER (WHERE previous_end+1=period_start) OVER links=3
)
SELECT * EXCLUDE(total),CASE WHEN status NOT IN ('UNVERIFIED','INCOMPLETE') THEN total END AS amount,
       status IN ('CONFLICT','UNVERIFIED','INCOMPLETE') AS needs_review FROM rolling;

-- Include the exact expected period even where no qualifying observation exists.
CREATE VIEW period_coverage AS
WITH expected AS (
 SELECT p.*,m.metric,m.kind,m.target
 FROM fiscal_periods p CROSS JOIN metric_targets m CROSS JOIN snapshot s
 WHERE (m.kind='quarter' OR (m.kind='annual' AND p.fiscal_q=4))
 AND p.expected_end<=s.cutoff
 QUALIFY row_number() OVER (PARTITION BY ticker,metric,kind ORDER BY expected_end DESC)<=target
), observed AS (
 SELECT ticker,metric,'quarter' AS kind,period_end,basis,status FROM quarterly_financials
 UNION ALL
 SELECT f.ticker,f.metric,'annual',f.period_end,'reported',coalesce(r.status,'REPORTED')
 FROM latest_facts f LEFT JOIN reconciliation r
 ON r.ticker=f.ticker AND r.metric=f.metric AND r.fy_end=f.period_end
 WHERE f.kind='annual'
)
SELECT e.ticker,e.metric,e.kind,e.fiscal_label,
       CASE WHEN e.kind='quarter' THEN e.fiscal_q END AS fiscal_q,
       CASE WHEN e.kind='quarter' THEN e.expected_start ELSE e.fy_start END AS expected_start,
       e.expected_end,e.calendar_source,o.period_end AS actual_end,o.basis,
       coalesce(o.status,'INCOMPLETE') AS status
FROM expected e LEFT JOIN observed o
 ON o.ticker=e.ticker AND o.metric=e.metric AND o.kind=e.kind
 AND abs(o.period_end-e.expected_end)<=CASE WHEN e.calendar_source='reference' THEN 0 ELSE 14 END;

CREATE VIEW missing_periods AS SELECT * FROM period_coverage WHERE actual_end IS NULL;

CREATE VIEW metric_coverage AS
WITH observations AS (
 SELECT ticker,metric,kind,expected_end,basis FROM period_coverage
 UNION ALL
 SELECT ticker,metric,kind,period_end,'reported' FROM latest_facts WHERE kind='instant'
)
SELECT i.ticker,m.metric,m.kind,m.target,
 count(DISTINCT o.expected_end) FILTER (WHERE o.basis='reported') AS reported,
 count(DISTINCT o.expected_end) FILTER (WHERE o.basis='derived') AS derived,
 CASE WHEN m.target IS NOT NULL THEN greatest(m.target-count(DISTINCT o.expected_end)
       FILTER (WHERE o.basis IS NOT NULL),0) END AS shortfall
FROM issuers i CROSS JOIN metric_targets m
LEFT JOIN observations o ON i.ticker=o.ticker AND m.metric=o.metric AND m.kind=o.kind
GROUP BY i.ticker,m.metric,m.kind,m.target;

CREATE VIEW ratio_quality AS
WITH components AS (
 SELECT r.ticker,r.period_start,r.period_end,r.unit,n.metric,
        r.amount AS revenue,f.amount AS numerator,
        r.status AS revenue_status,f.status AS numerator_status,
        greatest(r.available_on,f.available_on) AS available_on,
        greatest(r.validation_available_on,f.validation_available_on,r.available_on,f.available_on)
           AS validation_available_on,
        CASE WHEN 'CONFLICT' IN (r.status,f.status) THEN 'CONFLICT'
             WHEN 'UNVERIFIED' IN (r.status,f.status) OR r.amount=0 THEN 'UNVERIFIED'
             WHEN f.amount IS NULL OR r.amount IS NULL OR 'INCOMPLETE' IN (r.status,f.status) THEN 'INCOMPLETE'
             WHEN 'DERIVED' IN (r.status,f.status) THEN 'DERIVED'
             WHEN r.status='VERIFIED' AND f.status='VERIFIED' THEN 'VERIFIED'
             ELSE 'REPORTED' END AS status
 FROM quarterly_financials r CROSS JOIN (VALUES ('research_and_development'),('gross_profit')) n(metric)
 LEFT JOIN quarterly_financials f ON f.ticker=r.ticker AND f.metric=n.metric AND f.unit=r.unit
 AND f.period_start=r.period_start AND f.period_end=r.period_end
 WHERE r.metric='revenue'
)
SELECT *,CASE WHEN status IN ('VERIFIED','REPORTED','DERIVED')
              THEN 100*numerator/nullif(revenue,0) END AS percent,
       status IN ('UNVERIFIED','INCOMPLETE','CONFLICT') AS needs_review FROM components;

CREATE VIEW financial_ratios AS
SELECT ticker,period_start,period_end,unit,
 first(percent) FILTER (WHERE metric='research_and_development') AS rd_percent,
 first(status) FILTER (WHERE metric='research_and_development') AS rd_status,
 first(needs_review) FILTER (WHERE metric='research_and_development') AS rd_needs_review,
 first(available_on) FILTER (WHERE metric='research_and_development') AS rd_available_on,
 first(validation_available_on) FILTER (WHERE metric='research_and_development') AS rd_validation_available_on,
 first(percent) FILTER (WHERE metric='gross_profit') AS gross_margin_percent,
 first(status) FILTER (WHERE metric='gross_profit') AS gross_margin_status,
 first(needs_review) FILTER (WHERE metric='gross_profit') AS gross_margin_needs_review,
 first(available_on) FILTER (WHERE metric='gross_profit') AS gross_margin_available_on,
 first(validation_available_on) FILTER (WHERE metric='gross_profit') AS gross_margin_validation_available_on
FROM ratio_quality GROUP BY ticker,period_start,period_end,unit;
