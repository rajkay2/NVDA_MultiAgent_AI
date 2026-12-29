# Notebook 02B · Comparing retrieval strategies

[Run the notebook](../notebooks/01_Knowledge_Foundation/02B_Advanced_Hybrid_Retrieval.ipynb) to compare seven ways to find evidence in five company announcements from AMD, NVIDIA, Google, Arm and Oracle. The benchmark uses local CPU inference and costs $0 in paid API calls.

## Reproduce the run

Follow [02A preparation](indexing.md) first. If you already cached the public pages and encoder, skip the second command. The third command downloads a pinned, checksum-verified [MS MARCO MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and tokenizer once.

```powershell
uv sync --locked
uv run --locked python -m nvda_ai.rag.indexing.vectors --model --public
uv run --locked python -m nvda_ai.rag.retrieval.reranker
uv run --locked jupyter lab
```

Run all cells in order. Once prepared, the experiment runs offline. If a publisher revises a page, the benchmark checks passage fingerprints and stops on a mismatch. Review the changed passages and update the [judgments](../evaluation/golden_dataset/retrieval_02b.json) before adopting a new snapshot.

## Results for the December 2025 cutoff

| Configuration | Direct hits in top 5 | Recall@5 | NDCG@5 |
|---|---:|---:|---:|
| A · Dense cosine | 13/16 | .667 | .693 |
| B · BM25 | 15/16 | .563 | .657 |
| C · A and B with reciprocal rank fusion | 15/16 | .718 | .757 |
| D · C with cross-encoder reranking | 15/16 | .729 | .805 |
| E · D with conditional MMR | 15/16 | .716 | .801 |
| F · D with a second chunk size in fusion | 15/16 | .748 | .822 |
| G · F with conditional MMR | 15/16 | .735 | .818 |

**Use F as the quality baseline and retain B for diagnosis.** On Q01, the direct ROCm 7 passage AMD4 ranked 17th in dense search, third in BM25, ninth after fusion, 14th after reranking and 15th with multi-size reranking. Inspecting the lexical results helps distinguish a missing source from evidence lost during ranking. The small sample gives little basis for choosing between F and G on other documents.

## How to read the scores

- All 140 runs use the same 73 passages of up to 220 tokens. F and G map hits from 152 smaller passages to those same evidence IDs before fusion. Expanded parent context earns no additional credit.
- A grade of 3 directly answers the question, 2 supports it, 1 is topical and 0 is unassigned or irrelevant. Precision, recall and reciprocal rank use grades 2 and 3. Direct hits require 3. NDCG rewards higher grades near the top using exponential gain.
- Four questions lack direct evidence. Inspect their retrieved passages separately. They are excluded from quality averages, and the benchmark does not test automatic abstention.
- Maximal marginal relevance (MMR) runs only for questions manually flagged for diversity. Timings sum shared stages across all 20 questions. Execution order and warm caches can affect comparisons.
- Inspect `evaluation/results/02b/rankings.csv` for each top five and its grades. Join passage IDs to `citations.csv` for source details. Aggregate metrics appear in `scorecard.csv`. The CSV files stay local.

## 02B.1 · Retrieval diagnostics

Run [02B.1](../notebooks/01_Knowledge_Foundation/02B_1_Retrieval_Diagnostics.ipynb) with the same public snapshot and cached models. The [review overlay](../evaluation/golden_dataset/retrieval_02b_1.json) records changes to six questions, adds a separate AMD release question and defines five compound queries. The original 02B files stay unchanged. The revised benchmark contains 17 answerable and four unsupported individual questions. Only Q09 changed wording among the original 20. Compare methods within 02B.1 because grades and denominators changed.

| Path | Direct MRR@5 | NDCG@5 | Complete pairs | False abstentions |
|---|---:|---:|---:|---:|
| BM25 | .894 | .745 | 5/5 | 1 |
| BM25-clean | .931 | .791 | 5/5 | 0 |
| F | .971 | .854 | 4/5 | 1 |
| F-clean | .971 | .849 | 4/5 | 1 |
| Weighted | .971 | .846 | 4/5 | 1 |
| Protected | .971 | .845 | 5/5 | 1 |

F retained the highest single-question NDCG. Protecting the top three filtered BM25 results recovered the missing AMD version in the two-part question. This experiment uses fixed weights and a fixed number of reserved slots. It does not change the default retriever.

Each path rejected all four undisclosed financial requests. The lexical screen also flagged Q19 on five paths despite retrieving evidence about tenant sharing. Its thresholds are exploratory and the corpus lacks positive transaction examples. Use the flags for review only.

Inspect `evaluation/results/02b_1/rankings.csv` for grades, screening decisions and reasons, `coverage.csv` for missing facets and `scorecard.csv` for aggregate metrics. These outputs remain local.
