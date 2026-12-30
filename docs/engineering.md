# Notebook 01B · Financial and competitive data engineering

Run [Notebook 01](ingestion.md) with its original demo cutoff, then run all cells of [01B](../notebooks/01_Knowledge_Foundation/01B_Financial_and_Competitive_Data_Engineering.ipynb). Both work offline. The second notebook reads the first database in read-only mode.

## Reading the results

| Question | DuckDB object | Interpretation |
|---|---|---|
| How much history is available? | metric_coverage | Reported and derived period counts by issuer and metric. Missing data stays unknown. |
| Which year contains this quarter? | fiscal_calendar, reported_quarters | Annual reporting boundaries anchor the fiscal quarter. Calendar labels use period ends. |
| Should a fourth quarter be calculated? | reconciliation, derived_facts | Only additive measures with a matching annual basis and three contiguous quarters qualify. |
| Can I use a rolling figure? | trailing_twelve_months | Check needs_review, available_on and derived_quarters. Inspect unresolved differences before interpreting totals. |
| What fraction of revenue went to R&D? | financial_ratios | The numerator and denominator must cover identical dates. |
| What did a supplier deliver? | shipment_volumes | Keep estimated quantities distinct from reported shipments and future commitments. |

## Adding evidence

For local work, run 01 in local mode and set DEMO to False in 01B. Optionally supply products.csv, benchmarks.csv, shipment_volumes.csv and customer_commitments.csv under data/raw/engineering using the [sample column headers](../data/samples/engineering). Use ISO dates and publisher links. The supplemental quarters.csv is exclusive to demo mode. Local financial data comes from Notebook 01. Review evidence manually for comparability before joining products to offers.

## History and limits

Each version is stored under cache/notebook01-demo/engineering or data/processed/engineering. Its name fingerprints the source DuckDB file, configuration, calculation code and supplemental files. Unchanged inputs reuse a version. A fresh upstream ingestion can change the timestamp and create another version even with the same facts. Each archive has one ingestion_history record. Keep raw files separately to preserve historical documents.

## How to interpret financial quality

The **basis** records where a number came from. Its **status** describes the check. A reported amount can carry a conflict. A derived Q4 retains the annual and three quarterly accessions.

| Status | Meaning and use |
|---|---|
| VERIFIED | Reported values agree within the configured tolerance. This is arithmetic verification only. |
| DERIVED | A calculation depends on a residual. Cite the formula and inputs. |
| REPORTED | Direct evidence exists without a completed independent check. Qualify the result. |
| INCOMPLETE | Required observations are absent. Inspect `missing_periods`. |
| UNVERIFIED | An incompatible basis, ambiguous period or invalid denominator blocks use. |
| CONFLICT | A difference exceeds tolerance. The rolling amount remains visible for diagnosis. |

Filter on status before drawing conclusions. Both `trailing_twelve_months` and `ratio_quality` flag the final three states for review. A broken sequence has no rolling row. An incompatible four-quarter sequence has a null total. A ratio with a flagged component is withheld. Use `ratio_quality` to inspect numerator and denominator statuses separately. For a strict comparison require VERIFIED.

For each available annual flow, `reconciliation` shows missing components or incompatible inputs explicitly. Without an annual observation use `period_coverage` to inspect expected annual slots. A missing period means no eligible observation at the cutoff. It may still be awaiting publication.

**Timing.** The TTM availability date is the latest numerical input date. The validation availability date also includes later evidence used for classification. A later status must never be carried back into an earlier forecast. Rebuild 01 and 01B at the earlier cutoff to recover prior versions. Neither date independently proves verification.

## Configuration and fiscal calendars

The [reconciliation settings](../config/sources.yaml) list additive metrics. The tolerance is the greater of absolute USD and the annual magnitude multiplied by the configured relative fraction. Both default to zero. Use allowances only when supported by source rounding precision. The signed difference is preserved. Only tags sharing an explicit accounting basis are interchangeable. For example, after reviewing scope, an entry under `compatible_tags` such as `revenue: {SalesRevenueNet: Revenues}` would map that configured tag to the Revenues basis for all issuers. No such equivalence is enabled by default.

An optional `data/raw/engineering/fiscal_calendar.csv` supplies exact reference schedules for local mode. The header is `ticker,fy_start,q1_end,q2_end,q3_end,q4_end,fiscal_label,published`. Use ISO dates and one row per issuer and fiscal year. Schedules published after the cutoff are ignored. A reference schedule requires exact period-end matching.

Otherwise the loader anchors years to observed annual boundaries, estimates quarter ends and projects open or missing years. For 52/53-week calendars it assumes 13-week quarters and places an extra week in Q4 unless a reference schedule specifies otherwise. Projected years use 52 weeks. Estimated ends allow a 14-day matching window. Actual reported dates must still be contiguous for Q4 or TTM calculations. Without a reference or annual anchor, fiscal labels and specific missing dates are unknown. Coverage counts never substitute for a continuity check.
