"""Write a recall-eval set into Kijito: one memory per message, through the REST bulk write.

usage: kijito_ingest.py --data DIR --set funes-memory --base-url URL --idmap OUT.jsonl [--api-key-file F]
                        [--per-minute 60]

Each non-empty message of the set's listed sessions becomes one memory, in session-list order and message
order. Its content is the message's text exactly as the dataset's baseline.py builds it (reasoning, content,
tool-call names and arguments), with no prefix and no role label; every role is written. Each memory carries
the trace's `session_id`. Writes go to POST <base-url>/api/remember/batch, up to 60 memories a call.

The id of each new memory is mapped to its (session_id, message) in --idmap, which kijito_ask.py reads.

Our run used a local, single-user daemon with no auth (no --api-key-file). Against the hosted service, pass
a key with memory.write and --per-minute 60: a hosted account may write 60 memories a minute, counted per
memory, so the script sends one batch of 60 and waits a minute before the next (sharegpt-en's 6,738 memories
take about two hours). funes-memory's 38,703 memories need more than the free plan's 10,000-memory cap and
about eleven hours.

A refusal is retried only when the server says when to retry (a Retry-After header: the per-minute limit, or a
brief overload); the wait it names is honoured. A refusal without one (for example, the account is full) stops
the run with the server's message. If the connection fails instead, the script asks the server how many
memories the account holds (GET /api/stats), twice: 30 seconds and two minutes after the failure, because a
dropped connection does not stop the server and a batch it is still writing reads as not landed yet. Unchanged
both times means the batch never landed and it is sent again; any other count stops the run, because ids it
never received can't be mapped. The idmap is written as batches land, so a stopped run shows how far it got.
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
MAX_RETRIES = 30
RECHECK_AFTER = (30, 120)  # seconds after a dropped connection at which the memory count is read


class ConnectionFailed(Exception):
    """The request may or may not have reached the server."""


def headers_for(key):
    headers = {"Content-Type": "application/json", "User-Agent": UA}
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


def memory_count(base, key):
    """How many memories the account holds, from GET /api/stats (None if it can't be read)."""
    try:
        req = urllib.request.Request(base + "/api/stats", headers=headers_for(key))
        return int(json.load(urllib.request.urlopen(req, timeout=60))["result"]["memories"])
    except Exception:
        return None


def post(url, body, key):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers_for(key))
    waited = 0
    for attempt in range(MAX_RETRIES + 1):
        try:
            return json.load(urllib.request.urlopen(req, timeout=1800))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            retry_after = e.headers.get("Retry-After")
            # Only a refusal that says the write was not carried out, and says when to try again, is retried.
            # A 429 without Retry-After is not a rate limit (the hosted service answers a full account that
            # way), and retrying it would only repeat the refusal. A 502 or 504 comes from a proxy and does
            # not say whether the server wrote the batch, so it is handled like a failed connection.
            if e.code in (502, 504) or (e.code == 503 and not retry_after):
                raise ConnectionFailed(f"HTTP {e.code}")
            if attempt < MAX_RETRIES and e.code in (429, 503) and retry_after and retry_after.isdigit():
                wait = int(retry_after)
                if attempt == 0:
                    print(f"HTTP {e.code}: {detail}", flush=True)
                print(f"HTTP {e.code}, retrying in {wait}s", flush=True)
                time.sleep(wait + 1)
                waited += wait + 1
                continue
            raise SystemExit(f"HTTP {e.code} after {attempt} retries ({waited}s waiting): {detail}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ConnectionFailed(str(e))
    raise AssertionError("unreachable")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="the downloaded dataset directory")
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8765 or https://api.kijito.ai")
    ap.add_argument("--idmap", required=True, help="output: one line per memory, id -> (session_id, message)")
    ap.add_argument("--api-key-file", help="a file holding a key with memory.write (omit for a local daemon)")
    ap.add_argument("--per-minute", type=int, default=0,
                    help="write at most this many memories a minute (60 for a hosted account; omit locally)")
    a = ap.parse_args()
    batch = min(BATCH, a.per_minute) if a.per_minute > 0 else BATCH
    key = read_key(a.api_key_file)

    items = [(s, i, text) for s, i, _, text in messages(a.data, a.set)]
    print(f"{len(items)} non-empty messages, {sum(len(t) for _, _, t in items)} chars", flush=True)
    base = a.base_url.rstrip("/")
    url = base + "/api/remember/batch"
    start = memory_count(base, key)
    t0 = time.time()
    with open(a.idmap, "w", encoding="utf-8") as out:
        last = None
        for k in range(0, len(items), batch):
            chunk = items[k:k + batch]
            if a.per_minute > 0 and last is not None:
                # Count the minute from the previous answer, which the server stamped before it replied, so
                # the next batch never lands inside the same 60-second window.
                time.sleep(max(0.0, last + 60.0 * len(chunk) / a.per_minute - time.time()))
            body = {"memories": [{"content": t, "session_id": s} for s, _, t in chunk]}
            for tries in range(6):
                try:
                    res = post(url, body, key)
                    break
                except ConnectionFailed as e:
                    # Read the count twice, well apart: the server may still be writing this batch after the
                    # connection dropped, and a batch in flight reads as "not landed" (a resend would write it
                    # twice). Only a count that stays unchanged across both reads means it never landed.
                    time.sleep(RECHECK_AFTER[0])
                    now = memory_count(base, key)
                    if now == (None if start is None else start + k):
                        time.sleep(RECHECK_AFTER[1] - RECHECK_AFTER[0])
                        now = memory_count(base, key)
                    if start is None or now is None or now != start + k or tries == 5:
                        raise SystemExit(
                            f"batch at {k}: connection failed ({e}); the account holds {now} memories, expected "
                            f"{None if start is None else start + k} before this batch, so it can't be retried "
                            f"safely. Start again on a fresh account.")
                    print(f"batch at {k}: connection failed ({e}); it did not land, sending it again", flush=True)
            last = time.time()
            ids = [int(re.search(r"\[(\d+)\]", r).group(1)) for r in res["result"]]
            if len(ids) != len(chunk):
                raise SystemExit(f"batch at {k}: {len(ids)} ids for {len(chunk)} memories")
            for (s, i, t), mid in zip(chunk, ids):
                out.write(json.dumps({"id": mid, "session_id": s, "message": i, "chars": len(t)}) + "\n")
            out.flush()
            if (k // batch) % 20 == 0:
                done = k + len(chunk)
                print(f"{done}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(items)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
