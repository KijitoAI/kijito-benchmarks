#!/bin/bash
# usage: rerank.sh DATA OUT
# BM25 and BM25's first 30 messages reranked by BAAI/bge-reranker-v2-m3, by the dataset's own baseline.py
# (not ours), on funes-memory and sharegpt-en. Hits go to OUT/<set>/bm25.jsonl and
# OUT/<set>/BAAI--bge-reranker-v2-m3.jsonl. Needs a python with huggingface_hub, pyarrow and
# sentence-transformers (PY, default python3); the reranker model downloads from the Hub on first use.
set -e
DATA="$1"; OUT="$2"; : "${DATA:?usage: rerank.sh DATA OUT}" "${OUT:?usage: rerank.sh DATA OUT}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
cd "$DATA" && "${PY:-python3}" baseline.py --sets funes-memory sharegpt-en --out "$OUT"
