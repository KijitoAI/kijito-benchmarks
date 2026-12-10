"""Kijito as a store, through its public MCP endpoint (the same KijitoMCPClient every Kijito arm uses).

- ingest: kijito_remember_batch into one project per scope (project = the scope name).
- recall: kijito_recall(scope='project', project=<scope>, limit=k); the reader sees the reply text
  verbatim (context()), exactly as the STALE arms have always rendered it.
- revoke: kijito_correct by default (the original is retired: out of recall, kept for audit, stamped
  believed-false). revoke_mode='fade' writes the new fact and fades the old one with kijito_fade;
  revoke_mode='update' rewrites the old memory in place with kijito_update.
- preflight: the scope canary (two fresh projects share a phrase; project-scoped recall must not cross).
- problems: memories a recall returned from another project (leak check through kijito_get).
- update hints: kijito_remember_batch replies can name older memories a new one may update; the
  STALE agent-curated arm reads them through ingest_with_hints() and links real replacements with
  link_supersedes() (kijito_relate ... 'supersedes').
"""
from __future__ import annotations

import re

from ..client import (BATCH_MAX_ITEMS, KijitoAPIError, connect, leak_check, parse_recall,
                      parse_remembered_ids, reply_bodies, scope_canary)
from . import Store

REVOKE_MECHANISMS = {"correct": "kijito_correct", "fade": "kijito_fade", "update": "kijito_update in place"}
_FIRST_ID_RE = re.compile(r"\[(\d+)\]")


class KijitoStore(Store):
    name = "kijito"
    update_hints = True

    def __init__(self, client, *, revoke_mode: str = "correct", explain: bool = False, check_leaks: bool = True,
                 base_url: str | None = None):
        if revoke_mode not in REVOKE_MECHANISMS:
            raise ValueError(f"revoke_mode must be one of {sorted(REVOKE_MECHANISMS)} (got {revoke_mode!r})")
        self.client = client
        self.revoke_mode = revoke_mode
        self.revoke_mechanism = REVOKE_MECHANISMS[revoke_mode]
        self.explain = bool(explain)
        self.check_leaks = bool(check_leaks)
        self.base_url = (base_url or getattr(client, "base", "") or "").rstrip("/")
        ver = getattr(client, "server_version_info", None) or {}
        self.version = ver.get("commit")
        self._server = ver
        self._own: dict = {}
        self._leaks: dict = {}

    @classmethod
    def from_options(cls, via_api=None, api_key_file=None, client=None, kijito_revoke="correct",
                     api_explain=False, **_ignored):
        """Connect (GET /api/version + tools/list) and check the key can write, recall and get."""
        api, why = connect(via_api, api_key_file, client)
        if api is None:
            raise KijitoAPIError(why)
        return cls(api, revoke_mode=kijito_revoke, explain=api_explain, base_url=via_api)

    # ── the interface ─────────────────────────────────────────────────────────────────────────
    def ingest(self, scope, notes):
        ids = self.client.remember_batch(list(notes), scope) if notes else []
        self._own.setdefault(scope, set()).update(ids)
        return [str(i) for i in ids]

    def recall_text(self, scope, query, k) -> str:
        """The kijito_recall reply text, leak-checked when check_leaks is on."""
        text = self.client.recall(query, limit=k, scope="project", project=scope, explain=self.explain)
        if self.check_leaks:
            got = parse_recall(text)
            leaks = leak_check(self.client, got, self._own.get(scope, set()), scope)
            if leaks:
                self._leaks.setdefault(scope, {}).update({str(i): v for i, v in leaks.items()})
        return text

    def recall(self, scope, query, k):
        return reply_bodies(self.recall_text(scope, query, k))

    def context(self, scope, query, k):
        text = self.recall_text(scope, query, k)
        return (text or "(no relevant memories found)"), len(parse_recall(text))

    def is_empty(self, scope):
        # The STALE agent-curated arm's check, kept byte-for-byte (same query, same reading).
        existing = self.client.recall("anything", limit=1, project=scope, scope="project")
        return existing.startswith("No memories") or "Found 0" in existing

    def revoke(self, scope, old_id, old_text, new_text):
        oid = int(old_id)
        if self.revoke_mode == "correct":
            reply = self.client.call_tool("kijito_correct",
                                          {"original_id": oid, "content": new_text, "project": scope})
            new = [int(x) for x in _FIRST_ID_RE.findall(reply) if int(x) != oid]
            if new:
                self._own.setdefault(scope, set()).add(new[0])
        elif self.revoke_mode == "fade":
            self.ingest(scope, [new_text])
            reply = self.client.call_tool("kijito_fade", {"id": oid})
        else:
            reply = self.client.call_tool("kijito_update", {"id": oid, "content": new_text})
        return reply

    def preflight(self, scope_prefix):
        return scope_canary(self.client, scope_prefix, label="kijito-store")

    def problems(self):
        return {f"leak:{scope}": v for scope, v in self._leaks.items()}

    def info(self):
        return {"store": "kijito", "version": self.version, "base_url": self.base_url,
                "server_version": self._server.get("version"), "revoke_mechanism": self.revoke_mechanism,
                "ingest": "kijito_remember_batch, one project per scope",
                "recall": "kijito_recall scope=project limit=k; the reader sees the reply text verbatim",
                "recall_explain": self.explain, "leak_check": self.check_leaks}

    # ── Kijito-only: update hints (the STALE agent-curated arm) ───────────────────────────────
    def ingest_with_hints(self, scope, notes, importance=0.5):
        """(ids, reply_text): kijito_remember_batch in chunks of BATCH_MAX_ITEMS, the replies joined.
        The STALE agent-curated arm reads update hints from the reply text. Raises when a chunk's reply
        does not account for every item."""
        items = [{"content": m, "importance": importance, "scope": "project", "project": scope} for m in notes]
        ids, replies = [], []
        for k in range(0, len(items), BATCH_MAX_ITEMS):
            chunk = items[k:k + BATCH_MAX_ITEMS]
            part = self.client.call_tool("kijito_remember_batch", {"memories": chunk, "project": scope})
            got = parse_remembered_ids(part)
            if len(got) != len(chunk):
                raise RuntimeError(f"remember_batch stored {len(got)} of {len(chunk)}: {part[:200]}")
            ids += got
            replies.append(part)
        self._own.setdefault(scope, set()).update(ids)
        return ids, "\n".join(replies)

    def link_supersedes(self, new_id, old_id):
        return self.client.call_tool("kijito_relate", {"from_id": int(new_id), "to_id": int(old_id),
                                                       "rel_type": "supersedes"})
