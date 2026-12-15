# Versions

Everything the published numbers were measured with. All runs were local, on one Mac (Apple M5 Pro,
arm64, macOS 26.7), between 2026-12-11 and 2026-12-14.

## Dataset

| item | value |
|---|---|
| dataset | Hugging Face [`huggingface/recall-eval`](https://huggingface.co/datasets/huggingface/recall-eval) |
| revision | `dde312766314aa0e9b52a0066cad8b7bb8a21533` (last modified 2026-12-10) |
| license | Apache-2.0 (questions, session lists, code; funes-memory traces from `huggingface/funes-memory`; sharegpt traces from `shareAI/ShareGPT-Chinese-English-90k`) |
| sets run | `funes-memory` (240 questions, 139 sessions, 38,703 messages), `sharegpt` English (100 questions, 2,000 chats, 6,738 messages) |
| scorer | the dataset's `score.py` (sha256 `9a1bf21a…adb5`), run with the system Python 3.9.6 |
| file hashes | in [`scripts/download.py`](scripts/download.py), which checks them |

## Kijito

| item | value |
|---|---|
| engine (headline) | Kijito `main` at `a1beec18` (committed 2026-12-12 UTC), the build `api.kijito.ai/api/version` reported on 2026-12-14. It includes M666 (commit `b014d80b`), the change described under "The limit finding" in the README |
| engine (before M666) | Kijito at `600b6b0c` (committed 2026-12-10 UTC), what production ran when the first measurement was made |
| how it ran | a local single-user daemon from a source tree of that commit, no auth, no hosted service, plaintext storage |
| hosted arm (sharegpt-en only) | `api.kijito.ai` serving `a1beec18` (its `/api/version` before and after the run, 2026-12-14 17:33-20:00 UTC), graph database `0.17.2.post29+kijito` on Linux x86_64, a fresh free account created through `POST /api/agent-signup`, encrypted storage, the account's default recall settings (dense) |
| Python | 3.13.13 |
| embedder | `ibm-granite/granite-embedding-english-r2`, 768-d, as a static int8 ONNX export (`granite-embedding-english-r2.static-int8.onnx`, sha256 `1039d6197f6aaf959b7744115ef2f2aacb8ca8664ce5878ad18c529d9eace8fd`): the file our deployment records name as production's. Inputs truncated at 512 tokens. This export is Kijito's own and is not published |
| onnxruntime | 1.27.0 (CPU) |
| numpy / tokenizers / transformers | 2.4.6 / 0.22.2 / 5.9.0 |
| graph database | 0.17.1 from PyPI for the dense arms; Kijito's own build `0.17.2.post25+kijito` (macOS arm64) for the `a1beec18` and `600b6b0c` hybrid arms, because the PyPI build has no full-text index, and `0.17.2.post29+kijito.ga0aac53b6` (macOS arm64, the commit production's Linux build is made from) for the two post29 hybrid arms (2026-12-15). Dense hits are byte-identical under both builds (checked on sharegpt-en) |
| pyarrow (ingest scripts) | 24.0.0 |
| recall settings | production's recall settings as recorded in our deployment notes: the default (non-graph) recall engine, cross-encoder rerank off, keyword search off (dense) for the headline arm and on for the hybrid arms. Not re-read from the production server at run time |

## Mnemosyne

| item | value |
|---|---|
| package | `mnemosyne-memory==4.0.0`, wheel `mnemosyne_memory-4.0.0-py3-none-any.whl`, sha256 `3e80bff63921ab554d3dbc1716900e064c31744b7e60135d9975f73a73026a76`, installed with `[embeddings]` |
| source | <https://github.com/mnemosyne-oss/mnemosyne> (MIT) |
| Python | 3.12.13 (uv-managed) |
| embedder | the documented local default `BAAI/bge-small-en-v1.5` through fastembed, which serves `Qdrant/bge-small-en-v1.5-onnx-Q` (`model_optimized.onnx`), 384-d, int8; inputs truncated at 512 tokens; no query or document prefixes |
| libraries | SQLite 3.50.4, sqlite-vec 0.1.9, fastembed 0.9.1, onnxruntime 1.28.0, numpy 2.5.5, pyarrow 26.0.1 |

## BM25 and the reranker

| item | value |
|---|---|
| BM25 | SQLite FTS5 (Okapi BM25, k1 = 1.2, b = 0.75), through the dataset's `baseline.py`; `scripts/bm25.py` reproduces its hits byte for byte |
| reranker | `BAAI/bge-reranker-v2-m3` over BM25's first 30 messages, `max_length` 512, through the dataset's `baseline.py` (sha256 `c276050b…d62b`) |
| reranker environment | Python 3.12, torch 2.15.0, sentence-transformers 6.3.0, transformers 5.27.1, on the Mac's GPU (MPS) |
