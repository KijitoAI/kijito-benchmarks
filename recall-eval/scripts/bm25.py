"""BM25 (SQLite FTS5) over the same messages, written independently of the dataset's baseline.py.

usage: bm25.py --data DIR --set funes-memory --hits OUT.jsonl

Same tokenizer, same message text and the same query form (every distinct question token, OR-ed) as the
card's BM25 row. Its hits reproduce that row exactly on both sets (funes-memory 42 / 89 / 112 / 0.261,
sharegpt-en 23 / 90 / 94 / 0.513). We used it to check that our reading of message positions and of the
scoring matches the harness's. For BM25 reranked by a cross-encoder, run the dataset's own baseline.py
(see rerank.sh).
"""
import argparse
import json
import re
import sqlite3

from common import SETS, messages, paths

CJK = "぀-ヿ㐀-䶿一-鿿豈-﫿"
TOKEN = re.compile(f"[{CJK}]+|[^\\W_{CJK}]+")
CJK_RUN = re.compile(f"[{CJK}]+")


def tokens(text):
    out = []
    for t in TOKEN.findall(text.lower()):
        out += ([t[i:i + 2] for i in range(len(t) - 1)] or [t]) if CJK_RUN.fullmatch(t) else [t]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--hits", required=True)
    a = ap.parse_args()
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE m USING fts5(tokens, sid UNINDEXED, pos UNINDEXED, text UNINDEXED)")
    db.executemany("INSERT INTO m VALUES (?,?,?,?)",
                   ((" ".join(tokens(t)), s, i, t) for s, i, _, t in messages(a.data, a.set, strip=False, file_order=True)))
    with open(a.hits, "w", encoding="utf-8") as out:
        for line in open(paths(a.data, a.set)[2], encoding="utf-8"):
            q = json.loads(line)
            terms = sorted(set(tokens(q["question"])))
            rows = db.execute("SELECT sid, pos, text FROM m WHERE m MATCH ? ORDER BY bm25(m) LIMIT 8",
                              (" OR ".join(f'"{x}"' for x in terms),)).fetchall() if terms else []
            out.write(json.dumps({"id": q["id"], "hits": [[{"session_id": s, "message": p}] for s, p, _ in rows],
                                  "chars": sum(len(x) for _, _, x in rows)}) + "\n")


if __name__ == "__main__":
    main()
