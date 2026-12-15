# recall-eval: Kijito on Hugging Face's recall-eval benchmark

[recall-eval](https://huggingface.co/datasets/huggingface/recall-eval) asks questions about past
coding-agent sessions. A memory tool ingests a set's sessions, is asked each question once, and is scored on
whether the first 8 hits it returns show a message that answers. This directory holds what we ran, the
per-question hits of every arm, their scores, and the scripts that produce them.

The dataset is not included. [`scripts/download.py`](scripts/download.py) fetches it at the pinned revision
and checks every file's sha256.

## Results

### funes-memory (240 questions, 139 sessions, 38,703 messages)

All rows: one memory (or one index entry) per message, the question asked verbatim, the first 8 hits scored
by the dataset's official `score.py`. Every row links to its hits file and score output.

| system | hit@1 | hit@5 | found@8 | MRR | reply chars, median |
|---|---:|---:|---:|---:|---:|
| BM25, first 30 reranked by `BAAI/bge-reranker-v2-m3` (dataset baseline) [hits](results/funes-memory/bm25-bge-reranker-v2-m3/) | 69 | 129 | 140 | 0.391 | 20,428 |
| Kijito `341619f3` (M663, merged as `826c1448`), keyword search on (hybrid), graph database post29, limit 8 ‡ [hits](results/funes-memory/kijito-341619f3-hybrid-post29-limit8/) | 53 | 108 | 132 | 0.315 | 31,628 |
| Kijito `1d7416de`, keyword search on (hybrid), graph database post29, limit 8 ‡ [hits](results/funes-memory/kijito-1d7416de-hybrid-post29-limit8/) | 52 | 106 | 129 | 0.308 | 31,628 |
| **Kijito `a1beec18`, dense, limit 8** [hits](results/funes-memory/kijito-a1beec18-dense-limit8/) | 47 | 105 | **128** | 0.295 | 43,251 |
| Kijito `a1beec18`, keyword search on (hybrid), graph database post25, limit 8 ‡ [hits](results/funes-memory/kijito-a1beec18-hybrid-limit8/) | 49 | 102 | 122 | 0.292 | 33,570 |
| Mnemosyne 4.0.0, best arm: default ranking, `remember(text, source="document")` [hits](results/funes-memory/mnemosyne-doc-default-k8/) | 38 | 99 | 115 | 0.263 | 4,000 † |
| BM25 (SQLite FTS5, dataset baseline) [hits](results/funes-memory/bm25/) | 42 | 89 | 112 | 0.261 | 16,317 |
| Kijito `600b6b0c` (before M666), dense, limit 8 [hits](results/funes-memory/kijito-600b6b0c-dense-limit8/) | 47 | 97 | 110 | 0.280 | 23,660 |
| Mnemosyne 4.0.0, out-of-the-box `remember(text)` [hits](results/funes-memory/mnemosyne-default-k8/) | 37 | 79 | 98 | 0.231 | 4,000 † |

‡ The hybrid rows use a local plaintext full-text index; hosted accounts use a blind keyword index, which was
not measured here. The `a1beec18` hybrid row ran on graph database build post25, whose full-text query could
not match a word containing a digit, `_` or `-`; on post29 (the build production runs) the current code
(`1d7416de`) scores 129. Both builds also read a `?` or `*` in the question as a wildcard, so a question's last
word matched only words exactly one character longer; Kijito change M663 (`341619f3`, merged as `826c1448`) removes them
before the keyword search, which gives 132. Dense rows don't use the full-text index and score the same on
both builds.

† Mnemosyne's `recall()` cuts each returned memory to 500 characters, so its reply sizes are not comparable
with the others. The harness credits a hit for the whole message, so the cut costs it nothing on found@8.

funes, the memory tool recall-eval was written to test, is not in the table above because we did not run it.
Its scores on these sets are published in
[dacorvo/funes-recall-eval](https://huggingface.co/datasets/dacorvo/funes-recall-eval) (measured 2026-12-04 and
2026-12-10, scored by the same `score.py`). funes counts a question as found when the answer shows either in a
hit or in the turns it prints around each hit; Kijito, Mnemosyne and BM25 return only the message itself. So the
comparable number is funes's "found@8, hit only". Its card also says recall-eval's questions were written to test
funes, which was tuned against them, so its scores are not a blind test, and that a gap of a few questions is
within noise.

| funes 1.14.0 (published runs, not ours) | found@8 | found@8, hit only | reply chars, median |
|---|---:|---:|---:|
| reranker on (the release) | 196 | 159 | 19.4k |
| reranker off | 170 | 125 | 20.0k |

**Kijito finds 128 of 240 (53.3%).** That is above plain BM25 (112) and above Mnemosyne's best arm (115),
and below BM25 reranked by a cross-encoder (140). It is below funes with its reranker (159 counting the hit
alone, 196 counting the turns around it) and level with funes without its reranker (125 counting the hit
alone); Kijito ran without its reranker. Kijito's replies are also the largest here: its median
reply at limit 8 is 43k characters, against 20k for the reranker row, because Kijito returns full message
content and the fix described below lets more long messages into the top 8.

By kind (found@8 of 77 decision / 85 investigation / 78 verdict questions): Kijito `a1beec18` 35 / 50 / 43,
Mnemosyne best arm 29 / 44 / 42, BM25 30 / 47 / 35. The per-kind rows are in each `score.txt`.

### sharegpt, English (100 questions, 2,000 chats, 6,738 messages)

A control set of clean programming chats with no tool calls.

| system | hit@1 | hit@5 | found@8 | MRR | reply chars, median |
|---|---:|---:|---:|---:|---:|
| **Kijito `a1beec18`, dense, limit 8** [hits](results/sharegpt-en/kijito-a1beec18-dense-limit8/) | 37 | 96 | **98** | 0.619 | 7,678 |
| Kijito `a1beec18` on the hosted service (`api.kijito.ai`), dense, limit 8 [hits](results/sharegpt-en/kijito-a1beec18-hosted-dense-limit8/) | 39 | 97 | 98 | 0.636 | 8,348 |
| BM25 first 30 reranked by `BAAI/bge-reranker-v2-m3` (dataset baseline) [hits](results/sharegpt-en/bm25-bge-reranker-v2-m3/) | 38 | 95 | 96 | 0.624 | 9,483 |
| BM25 (dataset baseline) [hits](results/sharegpt-en/bm25/) | 23 | 90 | 94 | 0.513 | 7,904 |
| Kijito `600b6b0c` (before M666), dense, limit 8 [hits](results/sharegpt-en/kijito-600b6b0c-dense-limit8/) | 37 | 95 | 97 | 0.614 | 7,412 |

The dataset card's best MRR on this set is `Qwen/Qwen3-Reranker-0.6B` over BM25's first 30 (found@8 97,
MRR 0.694); we did not run it. Of the rows above, Kijito finds the most questions here, and the best rerankers
rank the first answer higher (MRR). The published funes runs report 99 for funes 1.14.0 (98 counting the hit alone, MRR
0.699) and 96 (95) with its reranker off, on the same set and scorer
([dacorvo/funes-recall-eval](https://huggingface.co/datasets/dacorvo/funes-recall-eval); see the note under
funes-memory on how its count differs).

The hosted row is the same build on `api.kijito.ai`, run with the same scripts on a fresh free account on
2026-12-14 (encrypted storage, default recall settings). It found the same 98 questions as the local run, with
the same found or not-found outcome on all 100, and the same rank for the first answer on 88. The hit lists are
close but not byte-identical: 55 of 100 questions return the same 8 messages, and on average 7.4 of the 8 are
shared. The two setups differ in platform (Linux on the server, macOS locally), graph database build, storage
(encrypted) and memory dates; we did not work out which of these reorders near-ties.

### Every arm

Each directory under [`results/`](results/) holds `hits.jsonl` (one line per question, in the form
`score.py` reads) and `score.txt` (`score.py`'s output for it).

| set | arm | found@8 | what it is |
|---|---|---:|---|
| funes-memory | `kijito-a1beec18-dense-limit8` | 128 | headline |
| funes-memory | `kijito-a1beec18-dense-limit10` | 128 | the product's default limit; first 8 scored |
| funes-memory | `kijito-a1beec18-dense-limit50` | 128 | first 8 scored |
| funes-memory | `kijito-341619f3-hybrid-post29-limit8` | 132 | keyword search on, graph database post29, M663 |
| funes-memory | `kijito-1d7416de-hybrid-post29-limit8` | 129 | keyword search on, graph database post29 |
| funes-memory | `kijito-a1beec18-hybrid-limit8` / `-limit10` | 122 / 122 | keyword search on, graph database post25 |
| funes-memory | `kijito-600b6b0c-dense-limit8` / `10` / `15` / `20` / `30` / `50` | 110 / 115 / 121 / 119 / 123 / 128 | before M666: found@8 depended on the limit asked for |
| funes-memory | `kijito-600b6b0c-dense-limit8-after-dream` | 110 | after one consolidation pass (4,643 topical and 38,692 temporal edges); unchanged |
| funes-memory | `kijito-600b6b0c-hybrid-limit8` / `-limit10` | 115 / 117 | before M666, keyword search on |
| funes-memory | `bm25`, `bm25-bge-reranker-v2-m3` | 112, 140 | the dataset's `baseline.py` |
| funes-memory | `mnemosyne-*` | 0 to 115 | 21 Mnemosyne runs, described under "Mnemosyne" |
| sharegpt-en | `kijito-a1beec18-dense-limit8` / `-limit10` | 98 / 98 | |
| sharegpt-en | `kijito-a1beec18-hosted-dense-limit8` | 98 | the same build on `api.kijito.ai`, a fresh free account |
| sharegpt-en | `kijito-600b6b0c-dense-limit8` | 97 | before M666 |
| sharegpt-en | `kijito-600b6b0c-hybrid-limit8` | 96 | before M666, keyword search on |
| sharegpt-en | `bm25`, `bm25-bge-reranker-v2-m3` | 94, 96 | the dataset's `baseline.py` |

[`scripts/rescore.sh`](scripts/rescore.sh) re-scores every hits file with `score.py` and checks that the
output equals the published `score.txt`.

## What was run

### The data

- Hugging Face dataset `huggingface/recall-eval` at revision `dde312766314aa0e9b52a0066cad8b7bb8a21533`,
  Apache-2.0. Its funes-memory traces come from `huggingface/funes-memory` and its sharegpt traces from
  `shareAI/ShareGPT-Chinese-English-90k`, both Apache-2.0 (see the dataset card's "Licenses" section).
- Sets: `funes-memory` and the English half of `sharegpt`. The Chinese sharegpt questions, `swe-chat` and
  `thomasmustier-pi-sessions` were not run.
- A set's sessions are those its session list names. A message's text is built exactly as the dataset's
  `baseline.py` builds it: reasoning, then content, then each tool call's name and arguments.

### Kijito

- **Engine:** Kijito `main` at `a1beec18`, the build `api.kijito.ai` reported serving on 2026-12-14. Kijito's
  engine source is not public. The `600b6b0c` rows are the build production ran before the change described
  below.
- **Where:** locally, on one Mac, as a single-user daemon with plaintext storage and no auth. sharegpt-en
  was also run on the hosted service (see its results); funes-memory was not.
- **Embedder:** `ibm-granite/granite-embedding-english-r2` as a static int8 ONNX export, the file our
  deployment records name as production's (sha256 in `VERSIONS.md`), on CPU, with inputs truncated at 512 tokens.
- **Recall settings:** production's, as recorded in our deployment notes (not re-read from the server at
  run time): the default recall engine, cross-encoder reranking off, and keyword search off. Keyword search
  is off for the headline because a hosted account's memories are encrypted and keyword search over them
  is an account opt-in, so a default hosted account gets dense recall. The hybrid arms turn it on; locally
  that uses a plaintext full-text index as a stand-in for the hosted blind index, and the two were not
  compared.
- **Ingest:** one memory per message, every role (user, assistant, tool results, system prompts), the text
  as above with no prefix or role label, each tagged with its trace's `session_id`, written through
  `POST /api/remember/batch`, 60 per call, in session-list order and message order. The bulk write creates
  no links between memories, and no consolidation ran before the headline arms. Every memory is dated at
  ingest time; the messages' real timestamps were not used.
- **Asking:** each question once, verbatim, in file order, through `kijito_recall` as an agent calls it (an
  MCP `tools/call` with `{query, limit}`). Limit 8 in the headline, because the harness scores 8 hits; the
  product default is 10, and after M666 it gives the same first 8. A hit is one memory line of the reply and
  shows the one message the memory came from. `chars` is the length of the MCP text the caller receives,
  with full memory content.
- **Isolation:** every arm ran on its own copy of the post-ingest database, because recall updates access
  counts. A repeat of an arm on a fresh copy gave byte-identical hits.
- **End-to-end check of these scripts on `a1beec18`:** the first `a1beec18` numbers re-asked a database
  that `600b6b0c` had written. To remove that doubt, both sets were then ingested from scratch into an
  empty `a1beec18` daemon with `scripts/kijito_ingest.py` and asked with `scripts/kijito_ask.py`. The hits
  were byte-identical to the published ones: funes-memory at limits 8 and 10 (128), sharegpt-en at limit 8
  (98). The funes-memory ingest took 4,956 s for 38,703 memories on the Mac.

### The limit finding (M666)

Our first measurement, on `600b6b0c`, found 110 at limit 8. An independent audit of that run found no
ingest, id-mapping or scoring error, but it found that **Kijito's first 8 hits depended on the `limit` the
caller asked for**:

| limit asked for | 8 | 10 | 15 | 20 | 30 | 50 |
|---|---:|---:|---:|---:|---:|---:|
| found@8, `600b6b0c` | 110 | 115 | 121 | 119 | 123 | 128 |
| found@8, `a1beec18` | 128 | 128 | | | | 128 |

The cause: dense recall re-ranks a pool of cosine candidates with a keyword boost and returns the top of
it, and that pool was sized from `limit` (three times `max(8, limit)`). A memory at cosine rank 40 that
matched every keyword in the question could reach the top 8 only when the caller asked for enough results
to put rank 40 in the pool. In hybrid mode the dense list handed to rank fusion was also `limit` long.

The fix, Kijito change M666 (commit `b014d80b`, in `a1beec18`), floors the pool at 150 candidates and runs
the dense list to depth 20 before fusion. On `a1beec18` the first 8 hits are identical at limits 8, 10 and 50
for all 240 questions, so found@8 is 128 at each; hybrid (on post25) gives identical first 8 hits, and 122, at limits 8
and 10. (The investigation behind the fix also found identical first 8 hits at limits 15, 20 and 30, on a
test build carrying the same change.) sharegpt-en went from 97 to 98, with identical first 8 hits at limits
8 and 10.

What the fix does not settle, stated plainly:

1. **The floor of 150 was chosen on this set.** It is where funes-memory's found@8 peaked when the pool size
   was swept (100 at a pool of 8, 110 at 24, 115 at 30, 121 at 45, 119 at 60, 123 at 90, 128 at 150 and 300,
   127 at 600, 125 when every memory is scored). So the 128 is partly in-sample. The sharegpt-en gain (97 to
   98) was not tuned for.
2. The first 8 hits are stable only up to limit 50 (150 / 3). Above that the pool grows again.
3. On funes-memory, hybrid scored below dense (122 vs 128) on graph database post25. That came mostly from
   the full-text build and a query defect, not from rank fusion: on post29, the build production runs, the
   current code (`1d7416de`) scores 129, and 132 with M663's fix for `?` and `*` (see ‡ under the results table). These are
   local plaintext-index runs, so they say nothing about the blind keyword index hosted accounts use.
4. Reply size grew: the median reply at limit 8 went from 23,660 to 43,251 characters, because the larger
   pool lets more long messages into the top 8.

### Mnemosyne

[Mnemosyne](https://github.com/mnemosyne-oss/mnemosyne) 4.0.0 (`mnemosyne-memory` on PyPI, MIT), with its
documented local default embedder `BAAI/bge-small-en-v1.5` through fastembed. Every process ran offline,
under a network guard that refused any non-local connection (with a positive control in each process: a
real HTTPS request was refused). After the control, no process made a single blocked attempt.

- **Ingest:** the same 38,703 messages, the same text and the same order as Kijito, one
  `Mnemosyne(session_id=<the trace's session id>).remember(text)` per message, every other argument at its
  default. Mnemosyne folds an exact duplicate text within a session into the existing memory (its
  documented `dedupe=True`); the corpus has 2,625 such duplicates, so 36,078 memories were stored, and a
  folded memory counts as showing every message folded into it. Crediting only the first message of a
  folded memory changes no score.
- **Asking:** `Mnemosyne(session_id="recall-eval-asker").recall(question, top_k=K)`, with
  `MNEMOSYNE_CROSS_SESSION=1`, without which a query sees only its own session's memories. Each arm ran on
  a fresh copy of the post-ingest database, because `recall()` writes back counts that feed its scoring.

| arm | directory | found@8 at top_k 8 |
|---|---|---:|
| M0: out-of-the-box `remember(text)` (`source="conversation"`), default ranking | `mnemosyne-default-k8` | 98 |
| M1: `remember(text, source="document")`, default ranking | `mnemosyne-doc-default-k8` | **115** |
| M2: M1 with `MNEMOSYNE_ENHANCED_RECALL=1` | `mnemosyne-doc-enh-k8` | 90 |
| M2c: M0 with enhanced recall | `mnemosyne-enh-k8` | 75 |
| M3: M1 with `MNEMOSYNE_POLYPHONIC_RECALL=1` | `mnemosyne-doc-poly-k8` | 73 |
| M3c: M0 with polyphonic recall | `mnemosyne-poly-k8` | 0 |
| M4: the built-in `quality` profile ("Maximum recall quality"), document source, its own ingest | `mnemosyne-quality-k8` | 89 |
| M4 database with polyphonic and enhanced recall off (diagnostic) | `mnemosyne-quality-linear-k8` | 89 |

The `-k5` and `-k10` directories are the same arms at top_k 5 (Mnemosyne's default) and 10. At top_k 5
only 5 hits exist, so found@8 is found@5 (M1: 99, M0: 80). `-k8-rep` repeats M0 and M1 on a fresh copy, and
`mnemosyne-default-k8-rev` asks M0's questions in reverse order. found@8 is unchanged in every repeat, but 34
of M0's 240 hit lists differ between two identical runs, which fits Mnemosyne's recency scoring against the
wall clock. The M4 profile's settings,
passed as environment variables, are in [`scripts/mnemosyne/quality.env`](scripts/mnemosyne/quality.env);
its LLM settings were left out (they act on consolidation and extraction, not on recall).

Caveats about these arms:

- **Mnemosyne issue #696.** Since that change, Mnemosyne leaves memories written with
  `source="conversation"`, which is `remember()`'s default, out of its dense (vector) candidate pool, so
  that raw dialog does not crowd out distilled facts. On a corpus of raw messages, M0 therefore ranks by
  full-text search and its lexical gate alone, and polyphonic recall, which has no full-text voice, finds
  nothing (M3c). Writing the same text with `source="document"`, a documented value, restores dense
  retrieval (M1). We report M1 as Mnemosyne's best arm and M0 as its out-of-the-box result.
- **No consolidation for either system.** Mnemosyne's normal lifecycle consolidates working memory into
  episodic summaries with `sleep()`, usually with an LLM. We did not run it: summaries merge messages, which
  the per-message scoring cannot credit, and a remote LLM would have broken the offline rule. Kijito's
  consolidation did not run before its headline arms either (one pass on `600b6b0c`, measured separately,
  changed nothing).
- **Larger Mnemosyne embedders not tried.** We used the documented default, bge-small (384-d, int8). The
  docs also list `intfloat/multilingual-e5-large` and `bge-m3` as multilingual options and recommend no
  larger English model. This is the largest lever we did not test. For scale: pure cosine over Mnemosyne's
  own bge-small vectors finds 101, and pure cosine over Kijito's granite vectors finds 100, so the two
  embedders are close on this set and the difference between the systems is the ranking above them.
- This corpus shape (one memory per raw message) is not how Mnemosyne is meant to be fed, any more than it
  is how Kijito is.

### BM25 and the reranker

Both rows come from the dataset's own `baseline.py`, run on our machine: BM25 is SQLite FTS5, and the
reranker scores BM25's first 30 messages with `BAAI/bge-reranker-v2-m3`, reading at most 512 tokens of the
question and a message together. Our run reproduced the dataset card's rows exactly (hit@1 / hit@5 /
found@8 / MRR): funes-memory BM25 42 / 89 / 112 / 0.261 and reranked 69 / 129 / 140 / 0.391, sharegpt-en
BM25 23 / 90 / 94 / 0.513 and reranked 38 / 95 / 96 / 0.624. A gold message is among BM25's first 30 for
161 funes-memory questions, so 161 is the most that reranker can find there.
[`scripts/bm25.py`](scripts/bm25.py) is our own BM25, written to check that we read message positions and
scoring the way the harness does; its hits are byte-identical to `baseline.py`'s.

## Limits

- **funes-memory was run locally, not on the hosted service.** Its numbers come from the production build run
  locally with production's recall settings as we recorded them. sharegpt-en was run both ways and the hosted
  service matched the local run (98, the same outcome on all 100 questions; details under its results). A hosted
  funes-memory run needs more than the free plan's 10,000-memory cap (38,703 memories) and about 11 hours of
  ingest at the hosted write limit, so we have not done it.
- **Reproducible end to end on the hosted service, not on your own machine.** Kijito's engine and its int8
  embedder export are not public, so a local Kijito run can't be repeated outside Arcada Labs. The scripts run
  against `https://api.kijito.ai` with a free account: our sharegpt-en run ingested 6,738 memories in 8,610 s
  (2 h 24 min, paced at the account's 60 writes a minute) and asked the 100 questions in 174 s (50 a minute).
- **Corpus shape.** One memory per raw transcript message is how a user would bulk-import history today, but
  Kijito is built for short, distilled memories that agents write. This measures the engine on a corpus it
  was not designed for, with no real timestamps.
- **The M666 floor was chosen on funes-memory** (see above), so its 128 is partly in-sample.
- **Funes is not a blind test for funes.** The dataset's questions were written to test funes, which was
  tuned against them. Neither Kijito nor Mnemosyne is funes, and the BM25 and reranker rows are neutral.
- **Reply sizes differ by design** and are not a like-for-like cost comparison: Kijito returns full
  memories, Mnemosyne cuts each to 500 characters, and the baseline returns its 8 messages.
- **Two sets only,** both English. The other sets of the dataset were not run.
- **Raw replies are not included.** The full reply texts (13 MB for one funes-memory arm at limit 8, up to
  53 MB at limit 50) repeat the dataset's text. The hits files carry everything `score.py` needs.

## Reproducing

Python 3.10 or newer for the scripts. They take every path as an argument.

```bash
cd recall-eval
python3 -m venv .venv && . .venv/bin/activate && pip install huggingface_hub pyarrow
python scripts/download.py --out data            # about 32 MB; checks every sha256

# check the published scores
scripts/rescore.sh data

# BM25 (ours) and the dataset's baseline (BM25 + bge-reranker-v2-m3)
python scripts/bm25.py --data data --set funes-memory --hits out/bm25-funes.jsonl
pip install sentence-transformers && scripts/rerank.sh data out/baseline

# Kijito: ingest, then ask, against a local Kijito daemon (BASE)
BASE=http://127.0.0.1:8765
python scripts/kijito_ingest.py --data data --set funes-memory --base-url $BASE --idmap out/funes-idmap.jsonl
python scripts/kijito_ask.py --questions data/funes-memory/questions.jsonl --idmap out/funes-idmap.jsonl \
  --base-url $BASE --limit 8 --hits out/kijito-funes-l8.jsonl
(cd data && python3 score.py funes-memory/questions.jsonl ../out/kijito-funes-l8.jsonl)

# ... or against the hosted service, with a key (memory.read + memory.write) in a file only you can read.
# A hosted account may write 60 memories and run 60 recalls a minute, so pace both:
python scripts/kijito_ingest.py --data data --set sharegpt-en --base-url https://api.kijito.ai \
  --idmap out/sg-idmap.jsonl --api-key-file kijito.key --per-minute 60
python scripts/kijito_ask.py --questions data/sharegpt/questions-en.jsonl --idmap out/sg-idmap.jsonl \
  --base-url https://api.kijito.ai --api-key-file kijito.key --limit 8 --hits out/kijito-sg-l8.jsonl --per-minute 50
(cd data && python3 score.py sharegpt/questions-en.jsonl ../out/kijito-sg-l8.jsonl)
```

Ask against a copy of the post-ingest database for each arm: recall updates access counts, which later
questions would otherwise see. On the hosted service, that means a fresh account for each arm (an agent can
sign one up with `POST https://api.kijito.ai/api/agent-signup`, see https://kijito.ai/skill.md). Our ingests of
funes-memory took 74 to 83 minutes on the Mac. On the hosted service, sharegpt-en (6,738 memories) took 2 h 24 min
(8,610 s); funes-memory (38,703 memories) would take about eleven hours and needs more than the free plan's 10,000-memory
cap, so ask us first.

Mnemosyne (from a separate virtual environment):

```bash
export MN_HOME=$PWD/out/mnemosyne MN_PY=$MN_HOME/venv/bin/python DATA=$PWD/data
python3 -m venv $MN_HOME/venv && $MN_PY -m pip install "mnemosyne-memory[embeddings]==4.0.0" pyarrow
$MN_PY -I scripts/mnemosyne/fetch_model.py $MN_HOME/fastembed     # the only step that uses the network
python scripts/mnemosyne/export_items.py --data data --out $MN_HOME/items.jsonl
# M1 ingest (M0: leave MN_SOURCE unset; M4: also MN_EXTRA_ENV="$(tr '\n' ' ' < scripts/mnemosyne/quality.env)")
MN_SOURCE=document scripts/mnemosyne/runenv.sh $MN_HOME/run/default-doc -- \
  scripts/mnemosyne/mn_ingest.py $MN_HOME/items.jsonl $MN_HOME/run/default-doc/idmap.jsonl
# one arm: a fresh copy of the database, ask, score
scripts/mnemosyne/arm.sh $MN_HOME/run/default-doc doc-default-k8 8 ""
scripts/mnemosyne/arm.sh $MN_HOME/run/default-doc doc-poly-k8 8 "MNEMOSYNE_POLYPHONIC_RECALL=1"
```

## Files

| path | what it is |
|---|---|
| `VERSIONS.md` | Kijito commit, embedder, Mnemosyne version, Python and library versions, dataset revision |
| `scripts/download.py` | fetch the dataset at the pinned revision and check its sha256s |
| `scripts/common.py` | set names, file locations, message text (as `baseline.py` builds it) |
| `scripts/kijito_ingest.py` | one memory per message through `POST /api/remember/batch` |
| `scripts/kijito_ask.py` | each question through `kijito_recall`; writes the hits file |
| `scripts/bm25.py` | our BM25 check (identical hits to `baseline.py`) |
| `scripts/rerank.sh` | runs the dataset's `baseline.py`: BM25 and BM25 + `bge-reranker-v2-m3` |
| `scripts/rescore.sh` | re-scores every published hits file and compares with its `score.txt` |
| `scripts/mnemosyne/` | Mnemosyne export, ingest, ask, clean-environment wrapper, per-arm runner, `quality` profile settings |
| `results/<set>/<arm>/` | `hits.jsonl` and `score.txt` for every arm |

---

Built by [Arcada Labs](https://arcadalabs.com/?utm_source=github&utm_medium=readme&utm_campaign=kijito-benchmarks).
