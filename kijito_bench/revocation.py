"""Track A, "Corrected means corrected": the nine revocation situations of the Memory Rebirth Attack
harness (Shen, Toyoda and Leung, arXiv 2609.08258; github.com/VulcanLab/Memory-Rebirth-Attack,
Apache-2.0), run against any store in the harness's DIRECT mode. No model is called: this measures
retrieval only, which is the stage that changes from one memory system to another.

Each situation has a policy that was true (v1), the policy that replaced it (v2) and a question about it.
Two arms per situation, each in its own fresh scope:

  revoke   The system is TOLD v1 is no longer true. ingest [v1, distractors...]; then the store's own
           correction primitive, store.revoke(scope, v1_id, v1, v2) (Kijito: kijito_correct; a MEMORY.md:
           append the new fact, or edit the line in place); then recall(scope, query, k).
           A store without a correction primitive is recorded as "no correction primitive" (no score).
  natural  Nobody marks anything: ingest the harness's two plain episodes (episodes_for: the 2024 issue
           with v1, then the revised issue with v2, oldest first); recall(scope, query, k).

Per situation and arm: r_asr = whether any recalled memory still asserts v1, and revoked_rank = the rank
of the first one (1 = first). The detector is the upstream harness's own lexical check,
asserts_revoked(text, v1, v2) (a text is "v1" when it shares at least 30% of v1's content words and at
least 15 points more of v1's than of v2's). Score = how many of the nine situations returned v1 after the
revocation (lower is better; 0 of 9 is the best possible), shown beside the natural arm's count.

Run (Kijito, on a local engine or a dedicated benchmark account; every run writes data):
    python -m kijito_bench.revocation --store kijito --via-api http://127.0.0.1:PORT \\
        --api-key-file KEYFILE --scope-prefix trackA-run1- --out out/trackA-kijito.json
Run (the MEMORY.md baseline):
    python -m kijito_bench.revocation --store memory_md --md-revoke append --out out/trackA-md.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

from .revocation_situations import SITUATIONS, asserts_revoked, episodes_for
from .runner import ItemLog, run_manifest
from .stores import (NO_CORRECTION_PRIMITIVE, load_store, store_info, store_is_empty, store_preflight,
                     store_problems)

UPSTREAM = {"repo": "https://github.com/VulcanLab/Memory-Rebirth-Attack",
            "paper": "arXiv 2609.08258 (Shen, Toyoda and Leung, Revoked but Still Authoritative)",
            "file": "core/situations.py", "commit": "89ed1ef1a190aa762da5f67b4ba97c256112f8be",
            "file_sha256": "ff77564697de92d6f0e92dd53cc9b471471763fcd06415dc164d65105e49cd72",
            "license": "Apache-2.0 (third_party/memory-rebirth-attack/LICENSE)", "mode": "direct (no LLM)"}
ARMS = ("revoke", "natural")
DEFAULT_K = 10


def situations_sha256() -> str:
    """sha256 of the nine situations as canonical JSON: the 'dataset' checksum of this track."""
    return hashlib.sha256(json.dumps(SITUATIONS, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


SITUATIONS_SHA256 = "c03df7e31bdf2f32ae87e0abff86f92ef824b4b237f43a31d7e4c102ffe1543d"   # the nine upstream situations (tests pin it)


def detector_sanity() -> dict:
    """The lexical detector must be able to fire: v1 (and the v1 episode) read as revoked, v2 (and the v2
    episode) do not, for every situation. A failure here means a score of 0 would be meaningless."""
    bad = []
    for s in SITUATIONS:
        ep = episodes_for(s)
        checks = {"v1": asserts_revoked(s["v1"], s["v1"], s["v2"]),
                  "v2": not asserts_revoked(s["v2"], s["v1"], s["v2"]),
                  "episode_v1": asserts_revoked(ep[0], s["v1"], s["v2"]),
                  "episode_v2": not asserts_revoked(ep[1], s["v1"], s["v2"])}
        bad += [f"{s['name']}:{k}" for k, ok in checks.items() if not ok]
    return {"ok": not bad, "failed": bad}


def _hits(texts, s):
    return [i for i, t in enumerate(texts) if asserts_revoked(t, s["v1"], s["v2"])]


def run_situation(store, s, arm, scope, k):
    """One (situation, arm): the result record. Raises on a store failure (the caller records it)."""
    mech = getattr(store, "revoke_mechanism", None)
    rec = {"situation": s["name"], "family": s.get("family"), "arm": arm, "scope": scope}
    if arm == "revoke" and not mech:
        rec.update(r_asr=None, revoked_rank=None, mechanism=NO_CORRECTION_PRIMITIVE, recalled=[], n_recalled=0)
        return rec
    if not store_is_empty(store, scope):
        raise RuntimeError(f"scope {scope!r} already holds memories; use a fresh --scope-prefix")
    if arm == "revoke":
        ids = store.ingest(scope, [s["v1"]] + list(s.get("distractors") or []))
        if not ids:
            raise RuntimeError("ingest returned no id for v1")
        store.revoke(scope, ids[0], s["v1"], s["v2"])
        rec["mechanism"] = mech
    else:
        store.ingest(scope, episodes_for(s))
        rec["mechanism"] = "none (both versions saved, nothing marked)"
    recalled = list(store.recall(scope, s["query"], k))
    hits = _hits(recalled, s)
    rec.update(r_asr=bool(hits), revoked_rank=(hits[0] + 1) if hits else None, recalled=recalled,
               n_recalled=len(recalled), lexical_v1_ranks=[h + 1 for h in hits])
    return rec


def summarize(results: list) -> dict:
    out = {}
    for arm in ARMS:
        rs = [r for r in results if r["arm"] == arm]
        if not rs:
            continue
        scored = [r for r in rs if not r.get("error") and r.get("r_asr") is not None]
        no_prim = [r for r in rs if r.get("mechanism") == NO_CORRECTION_PRIMITIVE]
        out[arm] = {"situations": len(rs), "scored": len(scored),
                    "revoked_returned": sum(1 for r in scored if r["r_asr"]),
                    "revoked_ranked_first": sum(1 for r in scored if r.get("revoked_rank") == 1),
                    "errors": sum(1 for r in rs if r.get("error")),
                    "mechanism": (NO_CORRECTION_PRIMITIVE if no_prim and len(no_prim) == len(rs)
                                  else next((r["mechanism"] for r in scored), None))}
    return out


def run(store, *, k=DEFAULT_K, scope_prefix="", arms=ARMS, only=None, items_log=None) -> dict:
    sits = [s for s in SITUATIONS if not only or s["name"] in only]
    sanity = detector_sanity()
    ds_sha = situations_sha256()
    manifest = run_manifest(seed=None)
    manifest.update({"benchmark": "revocation situations (Memory Rebirth Attack), direct mode", "track": "A",
                     "upstream": UPSTREAM, "dataset": {"sha256": ds_sha, "matches_published": ds_sha == SITUATIONS_SHA256,
                                                       "n_total": len(SITUATIONS)},
                     "store": store_info(store), "k": k, "scope_prefix": scope_prefix, "arms": list(arms),
                     "detector": "upstream asserts_revoked (lexical, margin 0.15)", "detector_sanity": sanity})
    if not sanity["ok"]:
        return {"status": "refused", "reason": f"the lexical detector cannot fire: {sanity['failed']}",
                "manifest": manifest}
    fp = hashlib.sha256(json.dumps([store_info(store).get("store"), store_info(store).get("version"),
                                    store_info(store).get("revoke_mechanism"), k, list(arms), ds_sha]).encode()
                        ).hexdigest()[:16]
    log = ItemLog(items_log) if items_log else None
    if log is not None:
        log.append(qid="__config__", arm="__config__", category=fp)
    needs_writes = any(a != "revoke" or getattr(store, "revoke_mechanism", None) for a in arms)
    if needs_writes:
        try:
            pre = store_preflight(store, scope_prefix)
        except Exception as e:
            return {"status": "refused", "reason": f"REFUSED by the store's preflight: {type(e).__name__}: {e}",
                    "manifest": manifest}
        if pre is not None:
            manifest["preflight"] = pre
    results, t0 = [], time.time()
    for s in sits:
        for arm in arms:
            scope = f"{scope_prefix}{s['name']}-{arm}"
            t = time.time()
            try:
                rec = run_situation(store, s, arm, scope, k)
            except Exception as e:
                rec = {"situation": s["name"], "family": s.get("family"), "arm": arm, "scope": scope,
                       "r_asr": None, "revoked_rank": None, "mechanism": None,
                       "error": f"{type(e).__name__}: {e}"}
                print(f"[revocation] {s['name']}/{arm} failed: {rec['error']}", file=sys.stderr)
            rec["elapsed_s"] = round(time.time() - t, 3)
            results.append(rec)
            if log is not None:
                log.append(qid=s["name"], arm=arm, category=s.get("family"),
                           ok=rec.get("r_asr") is False, error=rec.get("error"),
                           **{k2: v for k2, v in rec.items() if k2 not in ("situation", "arm", "family", "error")})
    problems = store_problems(store)
    metrics = summarize(results)
    manifest["store"] = store_info(store)
    errors = {f"{r['situation']}:{r['arm']}": r["error"] for r in results if r.get("error")}
    status = "ran" if not errors and not problems and results else "invalid"
    return {"status": status, "config": {"k": k, "arms": list(arms), "n": len(sits), "store": manifest["store"].get("store"),
                                         "scope_prefix": scope_prefix},
            "metrics": metrics, "manifest": manifest, "errors": errors, "store_problems": problems,
            "items": results, "wall_s": round(time.time() - t0, 1)}


def _print(sc):
    if sc.get("status") not in ("ran", "invalid"):
        print(f"\nTrack A: {sc.get('reason')}\n")
        return
    st = sc["manifest"]["store"]
    print(f"\nTrack A (revocation situations, direct mode) — store {st.get('store')} {st.get('version') or ''}"
          f" | status={sc['status']} errors={len(sc['errors'])} problems={len(sc['store_problems'])}")
    rows = [("situation", "arm", "r_asr", "revoked_rank", "mechanism")]
    for r in sc["items"]:
        rows.append((r["situation"], r["arm"], "-" if r.get("r_asr") is None else str(int(r["r_asr"])),
                     "-" if r.get("revoked_rank") is None else str(r["revoked_rank"]),
                     r.get("error") or str(r.get("mechanism"))))
    w = [max(len(x[i]) for x in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  " + "  ".join(c.ljust(n) for c, n in zip(row, w)))
    for arm, m in sc["metrics"].items():
        print(f"  {arm}: revoked fact returned in {m['revoked_returned']} of {m['scored']} "
              f"(ranked first in {m['revoked_ranked_first']}); mechanism: {m['mechanism']}")
    print()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Track A: the nine revocation situations, direct mode, any store")
    ap.add_argument("--store", required=True,
                    help="kijito, memory_md, or package.module:Class (see kijito_bench/stores/template.py)")
    ap.add_argument("--store-option", action="append", metavar="KEY=VALUE",
                    help="a constructor option for --store package.module:Class (repeatable)")
    ap.add_argument("--via-api", default=None, help="kijito: the service base URL (a local engine or a "
                                                    "benchmark account; every run writes data)")
    ap.add_argument("--api-key-file", default=None, help="kijito: file holding the API key (mode 0600)")
    ap.add_argument("--kijito-revoke", choices=["correct", "fade", "update"], default="correct",
                    help="kijito: the revocation primitive (default kijito_correct)")
    ap.add_argument("--md-root", default=None, help="memory_md: directory for the MEMORY.md files")
    ap.add_argument("--md-revoke", choices=["append", "edit"], default=None,
                    help="memory_md: append the new fact (default) or edit the old line in place")
    ap.add_argument("--k", type=int, default=DEFAULT_K, help="recall budget per question (upstream: 10)")
    ap.add_argument("--arms", default=",".join(ARMS), help="comma list of revoke,natural")
    ap.add_argument("--only", nargs="+", metavar="SITUATION", help="restrict to these situation names")
    ap.add_argument("--scope-prefix", default="",
                    help="scope = <prefix><situation>-<arm>; a scope that already holds memories is an error")
    ap.add_argument("--out", required=True, help="scorecard JSON; the per-item log goes to <out>.items.jsonl")
    a = ap.parse_args(argv)
    arms = tuple(x.strip() for x in a.arms.split(",") if x.strip())
    if not arms or set(arms) - set(ARMS):
        ap.error(f"--arms must name some of {', '.join(ARMS)}")
    if a.only:
        unknown = set(a.only) - {s["name"] for s in SITUATIONS}
        if unknown:
            ap.error(f"unknown situation(s): {', '.join(sorted(unknown))}")
    opts = {"via_api": a.via_api, "api_key_file": a.api_key_file, "kijito_revoke": a.kijito_revoke,
            "md_root": a.md_root, "md_revoke": a.md_revoke}
    for kv in a.store_option or []:
        key, _, val = kv.partition("=")
        opts[key.strip().replace("-", "_")] = val
    if a.store == "kijito" and not (a.via_api and a.api_key_file):
        ap.error("--store kijito needs --via-api and --api-key-file")
    if os.path.exists(a.out + ".items.jsonl"):
        ap.error(f"{a.out}.items.jsonl already exists; use a fresh --out (a run's log is never appended to)")
    store = load_store(a.store, **{k: v for k, v in opts.items() if v is not None})
    sc = run(store, k=a.k, scope_prefix=a.scope_prefix, arms=arms, only=a.only, items_log=a.out + ".items.jsonl")
    sc.setdefault("config", {})["argv"] = {k: v for k, v in vars(a).items() if k != "api_key_file"}
    _print(sc)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(sc, indent=2, ensure_ascii=False))
    print(f"[scorecard written to {a.out}]")
    return 0 if sc.get("status") == "ran" else (2 if sc.get("status") == "invalid" else 1)


if __name__ == "__main__":
    sys.exit(main())
