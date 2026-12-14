"""Ingest funes-memory into Mnemosyne 4.0.0: one Mnemosyne.remember() per message, documented defaults.
usage: mn_ingest.py ITEMS_JSONL OUT_MAP_JSONL [N]
Env (set by the wrapper): MNEMOSYNE_DATA_DIR, HERMES_HOME, MNEMOSYNE_FASTEMBED_CACHE_DIR, HF_HUB_OFFLINE=1, ...
A network guard (audit hook) refuses every non-AF_UNIX socket connect and every DNS lookup, and counts attempts.
"""
import sys, os, json, time, socket
BLOCKED = []
def _guard(event, args):
    if event == "socket.connect":
        sock = args[0]
        if getattr(sock, "family", None) != socket.AF_UNIX:
            BLOCKED.append(repr(args[1])); raise PermissionError(f"netguard: blocked connect {args[1]!r}")
    elif event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex", "socket.gethostbyaddr"):
        BLOCKED.append(f"{event}:{args[0]!r}"); raise PermissionError(f"netguard: blocked {event} {args[0]!r}")
sys.addaudithook(_guard)
# positive control: the guard must stop a real HTTPS request to the default remote embedding endpoint
import urllib.request
try:
    urllib.request.urlopen("https://openrouter.ai/api/v1/embeddings", timeout=5); print("NETGUARD FAILED"); sys.exit(2)
except Exception as e:
    print(f"netguard positive control ok: {type(e).__name__}: {e}"[:200], flush=True)
n_control = len(BLOCKED)

ITEMS, OUT = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else None
from mnemosyne.core import embeddings as E
assert not E._is_api_model(E._DEFAULT_MODEL), "would route embeddings to an API"
print("embedding model", E._DEFAULT_MODEL, "dim", E.EMBEDDING_DIM, "api_url_configured", repr(E._configured_api_url()),
      "threads", E._embedding_threads(), flush=True)
def _no_api(texts):
    raise RuntimeError("remote embedding API called")
E._embed_api = _no_api
from mnemosyne import Mnemosyne
import mnemosyne
print("mnemosyne", mnemosyne.__version__, "from", mnemosyne.__file__, flush=True)
SOURCE = os.environ.get("MN_SOURCE", "conversation")
print("remember source =", SOURCE, flush=True)
items = [json.loads(l) for l in open(ITEMS)]
if N: items = items[:N]
inst = {}
out = open(OUT, "w"); t0 = time.time(); drops = 0; folds = 0; seen = {}
lat = []
for k, it in enumerate(items):
    s = it["session_id"]
    m = inst.get(s)
    if m is None:
        m = inst[s] = Mnemosyne(session_id=s)
    a = time.time()
    mid = m.remember(it["text"]) if SOURCE == "conversation" else m.remember(it["text"], source=SOURCE)
    lat.append(time.time() - a)
    if mid is None:
        drops += 1
    elif mid in seen:
        folds += 1
    seen.setdefault(mid, 0)
    out.write(json.dumps({"id": mid, "session_id": s, "message": it["message"], "chars": len(it["text"])}) + "\n")
    if k % 1000 == 0:
        out.flush(); el = time.time() - t0
        print(f"{k+1}/{len(items)} {el:.0f}s eta {el/(k+1)*(len(items)-k-1):.0f}s drops {drops} folds {folds}", flush=True)
out.close()
lat.sort()
print(f"done {len(items)} in {time.time()-t0:.0f}s; drops(None) {drops}; folded into existing id {folds}; distinct ids {len([x for x in seen if x])}", flush=True)
print(f"remember latency median {lat[len(lat)//2]*1000:.1f} ms p90 {lat[int(len(lat)*.9)]*1000:.1f} ms", flush=True)
print(f"netguard: blocked attempts after control = {len(BLOCKED) - n_control}: {BLOCKED[n_control:][:20]}", flush=True)
