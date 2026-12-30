# 02C.1 · Structured financial retrieval

[Open the notebook](../notebooks/01_Knowledge_Foundation/02C_1_Structured_Financial_Retrieval.ipynb) after running [01](ingestion.md) and [01B](engineering.md) with the original demo cutoff of June 1, 2025. Start Jupyter with `uv run --locked jupyter lab` from the repository root. Run all cells. No downloads, model inference, API credentials or writes to financial databases are required.

The saved examples and assertions use synthetic data. No displayed amount represents a real issuer. The integrated 30-question evaluation belongs to 02C.3.

## Request and response

[Plan a request](../src/nvda_ai/rag/retrieval/intent.py) with a question and explicit cutoff date. Inspect the parsed issuers, metrics, period, count, alignment and route. The rule-based vocabulary is deliberately limited. Check the interpretation before use, particularly for unrecognized business lines or product qualifiers. Use the typed Request directly for a precise scope. A request has a single shared period definition and up to 20 observations per issuer and metric.

[Retrieve a result](../src/nvda_ai/rag/retrieval/financial.py) from approved queries with bound parameters. Financial and mixed requests run the financial portion only. Document and clarification routes return a reason without querying DuckDB. Mixed requests indicate that the document portion is pending.

| Mode | Selection |
|---|---|
| DEMO | Synthetic 01B archive in `cache/notebook01-demo/engineering` |
| LOCAL_RESEARCH | Non-synthetic 01B archive in `data/processed/engineering` |
| PUBLIC_DOCUMENTS | No financial retrieval |
| DIAGNOSTIC | Explicit archive version and diagnostic policy, inspection only |

The freshest build with matching mode and exact cutoff is selected unless the caller pins a version. The notebook pins the selected version across examples. Each result includes the snapshot ID, synthetic flag, dates, statuses, source accessions and gaps. Match citations by issuer, accession, metric and period. For earlier research, run 01 and 01B at the earlier cutoff. Filtering a later snapshot cannot reconstruct its historical validation state.

## How to interpret a result

- The default period is annual. Without a specific year, the latest ended fiscal slot anchors history, even when its filing is missing. History runs newest first. A missing slot stays visible. TTM with a specified year and no quarter targets year-end.
- Fiscal mode uses 01B's calendar and recognizes YYYY or FYyyyy labels, falling back to the fiscal end year for other labels. Calendar mode requires complete calendar boundaries. Exact mode accepts explicit start and end dates with one requested interval. Neither mode prorates financial amounts.
- Standard releases VERIFIED, REPORTED and DERIVED values. Strict releases VERIFIED only. Diagnostic puts available figures in a separate inspection field. INCOMPLETE, CONFLICT and UNVERIFIED never enter the released value. Annual flows inherit 01B reconciliation status even when the annual amount alone was filed.
- The status describes input quality. Read the formula to identify calculations. Ratios divide period-matched amounts. Quarterly gross margin and R&D intensity use 01B ratio checks. YoY growth compares the prior fiscal year and allows a one-day duration difference. Free cash flow subtracts positive capital spending from operating cash flow. Inventory is a balance.
- The comparison flag checks availability, actual dates and units across issuers. Economic comparability still requires reviewing accounting definitions and business scope.

## Demo checks

| Request | Expected behavior |
|---|---|
| NVDA Q4 FY2024 revenue | 32 derived from four cited inputs |
| Google FY2024 revenue in strict mode | 200 verified |
| AMD TTM revenue | Conflict withheld, 314 visible only in diagnostic inspection |
| Arm TTM revenue | No contiguous window |
| AMD and NVIDIA Q1 FY2025 R&D intensity | Both 12% with matched dates |
| NVIDIA Q1 FY2025 YoY revenue growth | 25% |
| AMD MI350 gross margin | Clarify product scope |

Run `uv run --locked pytest -q tests/integration/test_financial_retrieval.py` for isolated fixture checks. The test suite builds its own temporary snapshots.

## 02C.1A · Financial retrieval validation

Run [02C.1A](../notebooks/01_Knowledge_Foundation/02C_1A_Financial_Retrieval_Validation.ipynb) after preparing the same 01B demo snapshot. The notebook runs independently of the 02C.1 kernel. Its [validation layer](../src/nvda_ai/rag/retrieval/validated_financial.py) wraps the original parser and read-only financial queries. The original 02C.1 behavior is preserved for comparison.

Use `interpret(question, cutoff)` followed by `retrieve(root, intent)` from `nvda_ai.rag.retrieval.validated_financial`. For the signed cash-flow convention pass `capex="signed_outflow"` to the interpreter. The default is positive expenditure. A sign mismatch or nonpositive revenue denominator blocks the calculation. A negative operating margin remains valid when sales are positive.

| [Cases](../evaluation/golden_dataset/financial_02c_1a.json) | What the check establishes |
|---|---|
| V01–V04 | Product, segment and per-share requests stop before SQL. Unknown qualifiers also require clarification. |
| V05–V07 | A full fiscal year returns four slots. History keeps missing slots. Prior-year comparisons use the same fiscal quarter. |
| V08–V11 | The reported annual amount is separate from its quarterly reconciliation. A conflicting amount remains in the audit. |
| V12–V16 | Preserve each component status, distinguish numerical inputs from verification evidence and name missing TTM quarters. |
| V17–V19 | Compare aligned ratios and apply strict and diagnostic policies. |
| V20–V25 | Controlled inputs test denominator signs, losses, signed CapEx, 52/53-week years and differing accounting bases. |

### Reading a claim

- `basis` records whether the figure was reported, derived as a residual, calculated or missing. `status` summarizes validation. Conflict takes precedence over unverified and incomplete inputs. Each component retains its own status, dates, role and source records.
- `observed` is for inspection. Only `value` is available for release. Standard policy allows a directly reported annual amount with incomplete quarterly reconciliation as **qualified**. This exception does not extend to a conflicting amount or to calculations based on incomplete inputs. Strict requires verification. Diagnostic releases nothing.
- Use `report.released()` together with the report's cutoff, snapshot version, synthetic flag, gaps and `comparable` field. Retain qualifications. A false comparison flag blocks a joint conclusion even when individual amounts are available. A true flag checks technical compatibility only. Reviewing the economic scope of real disclosures still requires judgment.
- Cross-company comparisons check component accounting bases, units, scope and actual intervals. Same-quarter prior-year comparisons tolerate one day of duration variation for leap years. A 52/53-week discrepancy requires review.

The notebook writes local files under `evaluation/results/02c_1a/`. `cases.json` compares declared expectations with observed fields. `audit.json` contains the complete inspection trail including withheld amounts. `released.json` contains only releasable rows and report metadata. Keep the audit and case files separate from downstream results.

Run `uv run --locked pytest -q tests/integration/test_validated_financial.py` to reproduce the checks against a temporary demo archive. These cases cover 19 synthetic DuckDB requests and six controlled fixtures. Live financial disclosures and multiple historical snapshot vintages remain outside this evaluation.
