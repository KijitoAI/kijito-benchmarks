"""Ask each recall-eval question through kijito_recall and write the hits file score.py reads.

usage: kijito_ask.py --questions Q.jsonl --idmap IDMAP.jsonl --base-url URL --limit 8 --hits OUT.jsonl
                     [--raw RAW.jsonl] [--api-key-file F]

Each question is asked once, verbatim, in file order, as an agent calls it: an MCP `tools/call` of
`kijito_recall` with arguments {query, limit} at <base-url>/mcp/. A hit is one memory line (`- [id] ...`) of
the reply, in reply order, and it shows the one message the memory was made from. `chars` is the length of
the MCP text the caller receives (preamble, headers and full memory content).

--raw keeps every reply text (large: about 13 MB for funes-memory at limit 8).
"""
import argparse
import json
import re
import sys
import time
import urllib.request

from common import read_key

UA = "Mozilla/5.0 (recall-eval harness)"
LINE = re.compile(r"^- \[(\d+)\]", re.M)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--questions", required=True)
    ap.add_argument("--idmap", required=True, help="written by kijito_ingest.py")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--limit", type=int, default=8, help="the limit passed to kijito_recall (8 in our headline)")
    ap.add_argument("--hits", required=True)
    ap.add_argument("--raw")
    ap.add_argument("--api-key-file", help="a file holding a key with memory.read (omit for a local daemon)")
    a = ap.parse_args()
    key = read_key(a.api_key_file)

    idmap = {}
    for line in open(a.idmap, encoding="utf-8"):
        r = json.loads(line)
        idmap[r["id"]] = (r["session_id"], r["message"])
    questions = [json.loads(line) for line in open(a.questions, encoding="utf-8") if line.strip()]
    url = a.base_url.rstrip("/") + "/mcp/"
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "User-Agent": UA}
    if key:
        headers["Authorization"] = "Bearer " + key
    out = open(a.hits, "w", encoding="utf-8")
    raw = open(a.raw, "w", encoding="utf-8") if a.raw else None
    t0 = time.time()
    for n, q in enumerate(questions):
        body = {"jsonrpc": "2.0", "id": n, "method": "tools/call",
                "params": {"name": "kijito_recall", "arguments": {"query": q["question"], "limit": a.limit}}}
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        s = time.time()
        res = json.load(urllib.request.urlopen(req, timeout=600))
        dt = time.time() - s
        r = res.get("result") or {}
        if res.get("error") or r.get("isError"):
            raise SystemExit(f"{q['id']}: recall error {json.dumps(res)[:500]}")
        text = "".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        ids = [int(x) for x in LINE.findall(text)]
        unknown = [i for i in ids if i not in idmap]
        if unknown:
            raise SystemExit(f"{q['id']}: recalled ids not in the id map: {unknown}")
        hits = [[{"session_id": idmap[i][0], "message": idmap[i][1]}] for i in ids]
        out.write(json.dumps({"id": q["id"], "hits": hits, "chars": len(text)}) + "\n")
        out.flush()
        if raw:
            raw.write(json.dumps({"id": q["id"], "question": q["question"], "ids": ids, "seconds": round(dt, 3),
                                  "text": text}, ensure_ascii=False) + "\n")
        if n % 20 == 0:
            print(f"{n + 1}/{len(questions)} {time.time() - t0:.0f}s last {dt:.2f}s hits {len(ids)}", flush=True)
    print(f"done {len(questions)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
