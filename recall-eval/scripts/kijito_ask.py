"""Ask each recall-eval question through kijito_recall and write the hits file score.py reads.

usage: kijito_ask.py --questions Q.jsonl --idmap IDMAP.jsonl --base-url URL --limit 8 --hits OUT.jsonl
                     [--raw RAW.jsonl] [--api-key-file F] [--per-minute 50]

Each question is asked once, verbatim, in file order, as an agent calls it: an MCP `tools/call` of
`kijito_recall` with arguments {query, limit} at <base-url>/mcp/. A hit is one memory line (`- [id] ...`) of
the reply, in reply order, and it shows the one message the memory was made from. `chars` is the length of
the MCP text the caller receives (preamble, headers and full memory content).

--raw keeps every reply text (large: about 13 MB for funes-memory at limit 8).

Against the hosted service, pass --per-minute 50: a hosted account may run 60 recalls a minute. If the service
still refuses a recall for the rate limit, the script waits a minute and asks the same question again; a refused
recall was not carried out, so the retry is the question's only answer. Any other error stops the run.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

from common import read_key

UA = "Mozilla/5.0 (recall-eval harness)"
LINE = re.compile(r"^- \[(\d+)\]", re.M)


RATE_LIMITED = "Rate limit exceeded"
MAX_RETRIES = 10


def ask(url, body, headers, qid):
    """One recall. Retried only when the service refused it for the rate limit (an MCP error naming it, or an
    HTTP 429/503 with Retry-After), since a refused recall was not carried out. Returns (reply, seconds, text)."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    for attempt in range(MAX_RETRIES + 1):
        s = time.time()
        try:
            res = json.load(urllib.request.urlopen(req, timeout=600))
        except urllib.error.HTTPError as e:
            retry_after = e.headers.get("Retry-After")
            if attempt < MAX_RETRIES and e.code in (429, 503) and retry_after and retry_after.isdigit():
                print(f"{qid}: HTTP {e.code}, retrying in {retry_after}s", flush=True)
                time.sleep(int(retry_after) + 1)
                continue
            raise SystemExit(f"{qid}: HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
        dt = time.time() - s
        r = res.get("result") or {}
        text = "".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        if r.get("isError") and RATE_LIMITED in text and attempt < MAX_RETRIES:
            print(f"{qid}: {text.strip()[:120]} Retrying in 61s.", flush=True)
            time.sleep(61)
            continue
        if res.get("error") or r.get("isError"):
            raise SystemExit(f"{qid}: recall error {json.dumps(res)[:500]}")
        return res, dt, text
    raise SystemExit(f"{qid}: still rate limited after {MAX_RETRIES} retries")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--questions", required=True)
    ap.add_argument("--idmap", required=True, help="written by kijito_ingest.py")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--limit", type=int, default=8, help="the limit passed to kijito_recall (8 in our headline)")
    ap.add_argument("--hits", required=True)
    ap.add_argument("--raw")
    ap.add_argument("--api-key-file", help="a file holding a key with memory.read (omit for a local daemon)")
    ap.add_argument("--per-minute", type=int, default=0,
                    help="ask at most this many questions a minute (50 for a hosted account; omit locally)")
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
    last = None
    for n, q in enumerate(questions):
        body = {"jsonrpc": "2.0", "id": n, "method": "tools/call",
                "params": {"name": "kijito_recall", "arguments": {"query": q["question"], "limit": a.limit}}}
        if a.per_minute > 0 and last is not None:
            time.sleep(max(0.0, last + 60.0 / a.per_minute - time.time()))
        res, dt, text = ask(url, body, headers, q["id"])
        last = time.time()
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
