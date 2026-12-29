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

Exact reconciliation can flag rounding differences. The calculation assumes the configured duration measures are additive and their accounting scope is consistent. Validate that assumption before adding metrics or using a residual. A missing reconciliation row means insufficient compatible evidence. Calendar buckets do not adjust for different fiscal dates.
