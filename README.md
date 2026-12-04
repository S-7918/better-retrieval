# Better Retrieval (Day 9)

Hybrid retrieval pipeline and benchmark comparing Dense search, BM25 keyword search + Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking across 10 mixed Tamil/English queries.

## Run Benchmark

1. Activate your virtual environment and install dependencies: `pip install pypdf rank-bm25 sentence-transformers numpy`
2. Ingest documents: `python -m ingest.pipeline --input-dir sample_docs --output-dir store --strategy sentence`
3. Evaluate and generate `benchmark.md`: `python evaluate_day9.py`
