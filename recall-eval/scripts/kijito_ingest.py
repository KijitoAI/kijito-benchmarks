"""Write a recall-eval set into Kijito: one memory per message, through the REST bulk write.

usage: kijito_ingest.py --data DIR --set funes-memory --base-url URL --idmap OUT.jsonl [--api-key-file F]

Each non-empty message of the set's listed sessions becomes one memory, in session-list order and message
order. Its content is the message's text exactly as the dataset's baseline.py builds it (reasoning, content,
tool-call names and arguments), with no prefix and no role label; every role is written. Each memory carries
the trace's `session_id`. Writes go to POST <base-url>/api/remember/batch, 60 memories a call.

The id of each new memory is mapped to its (session_id, message) in --idmap, which kijito_ask.py reads.

Our run used a local, single-user daemon with no auth (no --api-key-file). Against the hosted service, pass
a key with memory.write; a full funes-memory ingest (38,703 memories) needs a raised memory cap.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

from common import SETS, messages, read_key

UA = "Mozilla/5.0 (recall-eval harness)"
BATCH = 60


def post(url, body, key):
    headers = {"Content-Type": "application/json", "User-Agent": UA}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(req, timeout=1800))
        except urllib.error.HTTPError as e:
            # only a refusal that says the write was not carried out is retried
            if e.code in (429, 502, 503, 504) and attempt < 4:
                print(f"HTTP {e.code}, retrying", flush=True)
                time.sleep(10 * (attempt + 1))
                continue
            raise


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="the downloaded dataset directory")
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8765 or https://api.kijito.ai")
    ap.add_argument("--idmap", required=True, help="output: one line per memory, id -> (session_id, message)")
    ap.add_argument("--api-key-file", help="a file holding a key with memory.write (omit for a local daemon)")
    a = ap.parse_args()
    key = read_key(a.api_key_file)

    items = [(s, i, text) for s, i, _, text in messages(a.data, a.set)]
    print(f"{len(items)} non-empty messages, {sum(len(t) for _, _, t in items)} chars", flush=True)
    url = a.base_url.rstrip("/") + "/api/remember/batch"
    t0 = time.time()
    with open(a.idmap, "w", encoding="utf-8") as out:
        for k in range(0, len(items), BATCH):
            chunk = items[k:k + BATCH]
            res = post(url, {"memories": [{"content": t, "session_id": s} for s, _, t in chunk]}, key)
            ids = [int(re.search(r"\[(\d+)\]", r).group(1)) for r in res["result"]]
            if len(ids) != len(chunk):
                raise SystemExit(f"batch at {k}: {len(ids)} ids for {len(chunk)} memories")
            for (s, i, t), mid in zip(chunk, ids):
                out.write(json.dumps({"id": mid, "session_id": s, "message": i, "chars": len(t)}) + "\n")
            out.flush()
            if (k // BATCH) % 20 == 0:
                done = k + len(chunk)
                print(f"{done}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(items)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
