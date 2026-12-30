# Notebook 02A · Building the document indexes

Start from the [workspace setup](getting_started.md) and run [01](ingestion.md) in demo mode. [01B](engineering.md) supplies the later financial workflow and is independent of vector indexing.

## One-time preparation

In PowerShell at the project root, install the locked dependencies and download Chroma's MiniLM encoder. The encoder archive is about 80 MB. Chroma checks the download against its expected checksum. No API key is used.

```powershell
uv sync --locked
uv run --locked python -m nvda_ai.rag.indexing.vectors --model
```

Optionally cache all five publisher pages. This is the only step that contacts the publishers.

```powershell
uv run --locked python -m nvda_ai.rag.indexing.vectors --public
uv run --locked jupyter lab
```

Open [02A](../notebooks/01_Knowledge_Foundation/02A_Document_Processing_and_Vector_Indexing.ipynb) and run all cells. The prepared workspace can operate offline. If the article set is incomplete the default run uses only the demo. Set MODES to a list containing just "public" to require the curated articles, or just "local" for the local Notebook 01 research manifest. A missing model stops execution. There is no paid fallback.

## Evidence scope

The [source registry](../config/public_documents.csv) records the page, publication date, edition date and article selector. The starting corpus includes [NVIDIA Blackwell](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing), [Google Ironwood](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/), [AMD Advancing AI](https://ir.amd.com/news-events/press-releases/detail/1255/amd-unveils-vision-for-an-open-ai-ecosystem-detailing-new-silicon-software-and-systems-at-advancing-ai-2025), [Arm Neoverse](https://newsroom.arm.com/news/enabling-ai-infrastructure-on-arm) and [Oracle’s AMD partnership](https://www.oracle.com/news/announcement/ai-world-oracle-and-amd-expand-partnership-to-help-customers-achieve-next-generation-ai-scale-2025-10-14/). The OCI article routes to the shared collection. All are publisher statements. Product announcements alone cannot establish actual shipment volumes, costs or independent performance.

The cutoff uses the later of publication and known edition dates. A downloaded page may change without a published revision. For historical backtesting, obtain dated archived copies and verify their content. Recheck selectors and dates before replacing cached articles. Original HTML remains in data/raw/notebook02a. Do not commit or redistribute raw documents, extracted passages, embeddings or local indexes.

## Index contract

- Demo and local inputs come from the matching 01 document manifest. A changed raw fingerprint requires a fresh ingestion. This includes a checkout that changes line endings.
- MiniLM on CPU produces 384-dimensional vectors. Chunks target 220 content tokens with up to 32 tokens of overlap. Token counts are checked without truncation. Page zero means unknown. Plain text can lose layout, so inspect complex tables and scanned PDFs separately.
- The versioned path is knowledge_base/chromadb/{corpus}/{encoder}/{version}. Each directory holds five cosine collections, index.json and chunks.jsonl. Only open a completed version with index.json. Identical content can share a cached vector while keeping separate citation IDs. Removing a document produces a different snapshot. Keep old versions separate.
- Notebook 02B should index the same chunks.jsonl IDs with BM25 and use the same cutoff, corpus and embedding space. It should not merge results from historical versions. The preview is a wiring test, not a ranking evaluation.
- The optional HostedEncoder adapter requires a supplied client and explicit paid opt-in. It sends passage text to the provider and uses a separate model namespace. It is outside the offline notebook and has not been tested with a live service. Future budget enforcement must precede automatic use.
