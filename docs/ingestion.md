# Notebook 01 · Offline ingestion guide

From the repository root, run `uv sync --locked`, then `uv run --locked jupyter lab`. Open [Notebook 01](../notebooks/01_Knowledge_Foundation/01_Data_Ingestion.ipynb) and choose **Run All**. Once dependencies are installed, demo and local modes need no internet, account or API key.

## Input modes

| Mode | Input | Output |
|---|---|---|
| demo (default) | Fictional [offline examples](../data/samples/offline) with a June 1, 2025 cutoff | cache/notebook01-demo |
| local | Your saved files under data/raw | data/processed |
| refresh (explicit opt-in) | SEC indexes, primary HTML filings and Company Facts plus saved local inputs | data/raw and data/processed |

The sample includes two filings per issuer, one curated HTML file and four billing examples. A default run should show 9 documents, 16 facts, 4 offers and no issues. A second run should reuse 9 text files. The short sample tests mechanics only. Five years of annual coverage and three years of detailed coverage are configurable targets in [sources.yaml](../config/sources.yaml).

## Preparing local data

1. Place saved EDGAR JSON responses under `data/raw/companies/<ticker>/sec_filings/` as `submissions.json` and `companyfacts.json`. Preserve referenced historical submission filenames for the selected window. Save primary HTML as the hyphenated accession plus `.html`. See [SEC API definitions](https://www.sec.gov/search-filings/edgar-application-programming-interfaces).
2. Add optional public PDF and HTML sources to `data/raw/curated.csv` following [the header example](../data/samples/offline/curated.csv). Use real publisher URLs, publication dates and paths relative to data/raw. Review extraction against the original, especially tables, images, exhibits and OCR. Do not copy synthetic rows into research inputs.
3. Register observed public prices in `data/raw/prices.csv` using [the price schema](../data/samples/offline/prices.csv). Keep provider codes from the registry, USD, ISO dates and exact billing units. Capture prices manually. There is no automatic scrape of dynamic cloud price pages.
4. Change MODE to local and set CUTOFF to your research date. Run all cells. Review missing sources and accepted rows before querying the database. Keep raw inputs for future rebuilds.

If later enabling live SEC requests, supply SEC_CONTACT_EMAIL privately in a local .env and select refresh. Follow [SEC fair access guidance](https://www.sec.gov/about/developer-resources). Use one downloader at a time. The fetcher only requests primary documents, not exhibits. A 6-K may cover an event rather than results. Review it before relying on it. Financial parsing currently selects configured USD US GAAP tags and standard period lengths. Missing Q4 values are not inferred from annual reports.

## Outputs and checks

Open research.duckdb in read-only mode. The snapshot table identifies the cutoff and synthetic status. Use facts for version history, latest_facts for the latest eligible disclosure per matching period, coverage for distinct revenue periods and cloud_prices for prices. Compare like periods and review overlapping tags or restatements before drawing conclusions. A filing date cutoff is end-of-day and does not establish intraday availability.

The documents table and document_manifest.csv connect source files to hashed text, accession, publication date and intended ChromaDB collection. The issues table and issues.csv capture missing indexes, rejected files and invalid rows. summary.json records counts. Malformed SEC indexes and identity mismatches stop the run. Processed text is cached by parser version and source hash. Only the active manifest should feed Notebook 02 because older text may remain on disk.

Run `uv run --locked pytest -q` for the offline suite. All generated datasets are ignored by Git. Commit only synthetic examples and review notebook outputs before sharing.
