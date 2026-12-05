# Better Retrieval (Day 9)

A hybrid document retrieval pipeline and evaluation harness comparing dense semantic search, BM25 lexical search combined via Reciprocal Rank Fusion (RRF), and cross-encoder reranking across 10 mixed Tamil/English queries.

## Architecture & Pipeline

1. **Ingestion (`ingest/pipeline.py`)**
   - Parses `.pdf`, `.md`, and `.txt` files from the input directory and normalizes whitespace.
   - Chunks text using selectable `--strategy` (`fixed` sliding window with overlap or `sentence` boundary grouping).
   - Encodes chunks into normalized embeddings using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` and saves chunk records + metadata to `store/`.
2. **Retrieval & Reranking (`retrieval.py`)**
   - **Baseline (`search_baseline`)**: Top-k cosine similarity search over dense embeddings.
   - **Hybrid (`search_hybrid`)**: Combines dense retrieval rankings and `BM25Okapi` keyword rankings (using a mixed Tamil `\u0B80-\u0BFF` and English/alphanumeric tokenizer) via Reciprocal Rank Fusion (`k = 60`).
   - **Hybrid + Rerank (`search_hybrid_rerank`)**: Takes top fused candidates and re-scores `(query, chunk_text)` pairs with `BAAI/bge-reranker-v2-m3`.
3. **Evaluation (`evaluate_day9.py`)**
   - Runs 10 mixed Tamil/English test queries against `baseline`, `hybrid`, and `hybrid_rerank`.
   - Computes **Hit Rate@3** and writes the comparison report to `benchmark.md`.

## Repository Structure

- `ingest/pipeline.py` — Document parser, chunkers (`fixed` / `sentence`), embedding generator, and JSON store writer
- `retrieval.py` — Dense, BM25, RRF fusion, and cross-encoder reranking implementation
- `evaluate_day9.py` — 10-query mixed Tamil/English evaluation runner and `benchmark.md` generator
- `benchmark.md` — Benchmark results comparing Baseline vs. Hybrid vs. Hybrid + Reranking
- `sample_docs/` — Input documents (`.pdf`, `.md`, `.txt`)
- `store/` — Generated chunk JSON files with embeddings and metadata
- `.gitignore` — Ignores `.venv/`, `__pycache__/`, and cache directories

## Setup & Commands (PowerShell)

1. Activate the virtual environment and install dependencies:
   `.\.venv\Scripts\Activate.ps1`
   `pip install pypdf rank-bm25 sentence-transformers numpy`

2. Ingest documents into `store/`:
   `python -m ingest.pipeline --input-dir sample_docs --output-dir store --strategy sentence`

3. Run the Day 9 benchmark and view `benchmark.md`:
   `python evaluate_day9.py`
   `Get-Content benchmark.md`

## Notes & Troubleshooting

- If `BAAI/bge-reranker-v2-m3` is slow to download or constrained by memory, switch `reranker_model` in `retrieval.py` to a lighter multilingual cross-encoder (such as `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) and record any blockers in `benchmark.md`.

## Evaluation Deliverable
- Verified Hit Rate@3 comparison across Baseline, Hybrid (BM25 + RRF), and Cross-Encoder reranking on 10 Tamil/English queries in enchmark.md.
