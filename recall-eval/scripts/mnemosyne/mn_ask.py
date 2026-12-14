"""Ask each recall-eval question verbatim through Mnemosyne.recall(query, top_k=K); map hits back to (session, message).
usage: mn_ask.py QUESTIONS IDMAP K OUT_HITS OUT_RAW [reverse]
Arm config comes from env (MNEMOSYNE_POLYPHONIC_RECALL / MNEMOSYNE_ENHANCED_RECALL / weights ...), set by the wrapper.
A hit = one returned result row; its id maps to every message that was folded into it at ingest (exact same text, same
session). A result whose id is not a memory written at ingest (e.g. a derived row) is kept as an empty hit so ranks
are preserved. chars = sum of len(content) of the returned rows (what the caller gets as memory text).
"""
import sys, os, json, time, socket
BLOCKED = []
def _guard(event, args):
    if event == "socket.connect":
        if getattr(args[0], "family", None) != socket.AF_UNIX:
            BLOCKED.append(repr(args[1])); raise PermissionError(f"netguard: blocked connect {args[1]!r}")
    elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex", "socket.gethostbyaddr"):
        BLOCKED.append(f"{event}:{args[0]!r}"); raise PermissionError(f"netguard: blocked {event} {args[0]!r}")
sys.addaudithook(_guard)
import urllib.request
try:
    urllib.request.urlopen("https://openrouter.ai/api/v1/embeddings", timeout=5); print("NETGUARD FAILED"); sys.exit(2)
except Exception as e:
    print(f"netguard positive control ok: {type(e).__name__}"[:200], flush=True)
n_control = len(BLOCKED)
Q, MAP, K, OUT, RAW = sys.argv[1:6]
REV = len(sys.argv) > 6 and sys.argv[6] == "reverse"
K = int(K)
from mnemosyne.core import embeddings as E
assert not E._is_api_model(E._DEFAULT_MODEL)
def _no_api(texts): raise RuntimeError("remote embedding API called")
E._embed_api = _no_api
from mnemosyne import Mnemosyne
idmap = {}
for l in open(MAP):
    r = json.loads(l)
    if r["id"]:
        idmap.setdefault(r["id"], []).append({"session_id": r["session_id"], "message": r["message"]})
qs = [json.loads(l) for l in open(Q) if l.strip()]
order = list(reversed(qs)) if REV else qs
flags = {k: v for k, v in os.environ.items() if k.startswith("MNEMOSYNE_")}
print("flags", json.dumps(flags, sort_keys=True), flush=True)
m = Mnemosyne(session_id="recall-eval-asker")
tiers = {}; res_by = {}; t0 = time.time(); unknown_total = 0; lat = []
for n, q in enumerate(order):
    s = time.time(); rows = m.recall(q["question"], top_k=K); dt = time.time() - s; lat.append(dt)
    hits = []; ids = []; chars = 0
    for r in rows:
        rid = r.get("id"); ids.append(rid); chars += len(r.get("content") or "")
        tiers[r.get("tier")] = tiers.get(r.get("tier"), 0) + 1
        src = r.get("source_memory_id") or (rid[len("memoria_source_"):] if isinstance(rid, str) and rid.startswith("memoria_source_") else rid)
        h = idmap.get(src)
        if h is None: unknown_total += 1; h = []
        hits.append(h)
    res_by[q["id"]] = ({"id": q["id"], "hits": hits, "chars": chars},
                       {"id": q["id"], "question": q["question"], "ids": ids, "seconds": round(dt, 4),
                        "rows": [{k: (v if isinstance(v, (str, int, float, type(None))) else str(v))[:300] if isinstance(v, str) else v
                                  for k, v in r.items() if k in ("id", "tier", "score", "source", "session_id", "content", "memory_type", "source_memory_id")} for r in rows]})
    if n % 40 == 0:
        print(f"{n+1}/{len(qs)} {time.time()-t0:.0f}s last {dt:.2f}s hits {len(rows)}", flush=True)
with open(OUT, "w") as o, open(RAW, "w") as w:
    for q in qs:
        h, r = res_by[q["id"]]; o.write(json.dumps(h) + "\n"); w.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
lat.sort()
nh = [len(res_by[q["id"]][0]["hits"]) for q in qs]
print(f"done {len(qs)} in {time.time()-t0:.0f}s; latency median {lat[len(lat)//2]*1000:.0f} ms p90 {lat[int(len(lat)*.9)]*1000:.0f} ms max {lat[-1]*1000:.0f} ms", flush=True)
print(f"hits per question: min {min(nh)} max {max(nh)} zero {sum(1 for x in nh if x==0)}; unmapped result rows {unknown_total}", flush=True)
print("result tiers", json.dumps(tiers), flush=True)
print(f"netguard: blocked attempts after control = {len(BLOCKED) - n_control}: {BLOCKED[n_control:][:20]}", flush=True)
