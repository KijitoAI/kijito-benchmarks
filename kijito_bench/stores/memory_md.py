"""The plain notes-file baseline: one MEMORY.md per scope, loaded WHOLE into the reader's context.

This is how most agents remember today: a markdown file the agent appends to and that is read in full at
the start of every session. So:

- ingest(scope, notes): append each note to the scope's file as one '- <note>' entry (a note's own line
  breaks become indented continuation lines, so an entry never splits).
- recall(scope, query, k): the WHOLE file, oldest entry first; `query` and `k` are ignored (a notes
  file has no search). When the file is longer than `budget_tokens`, the OLDEST entries are dropped
  until it fits (the agent's context is finite; the newest notes are the ones kept). The budget and how
  many entries were dropped are recorded.
- context(): the file text itself (what an agent would read).
- revoke(scope, old_id, old_text, new_text): the agent's natural move with a notes file.
    revoke_mode='append' (default): append the new fact; the old line stays.
    revoke_mode='edit': rewrite the old entry in place with the new fact (the agent finds and edits the
    line), so the old text is gone.

Token counts use the harness tokenizer (kijito_bench.llm.context_tokens: tiktoken o200k_base when it is
installed, else a disclosed chars/4 estimate).
"""
from __future__ import annotations

import os
import re
import tempfile

from . import Store

REVOKE_MECHANISMS = {"append": "append the new fact (old line kept)",
                     "edit": "edit the old line in place"}
DEFAULT_BUDGET_TOKENS = 100_000
_HEADER = "# MEMORY.md\n\n"


def _slug(scope: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", scope).strip("._") or "scope"
    return s[:180]


class MemoryMdStore(Store):
    name = "memory_md"
    version = "memory_md/1"

    def __init__(self, root: str | None = None, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                 revoke_mode: str = "append", md_root: str | None = None, md_budget_tokens: int | None = None,
                 md_revoke: str | None = None, **_ignored):
        # The md_* spellings are what the runners pass (so one options dict can serve every store).
        root = md_root or root
        budget_tokens = md_budget_tokens or budget_tokens
        revoke_mode = md_revoke or revoke_mode
        if revoke_mode not in REVOKE_MECHANISMS:
            raise ValueError(f"revoke_mode must be one of {sorted(REVOKE_MECHANISMS)} (got {revoke_mode!r})")
        self.root = root or tempfile.mkdtemp(prefix="memory-md-")
        os.makedirs(self.root, exist_ok=True)
        self.budget_tokens = int(budget_tokens)
        self.revoke_mode = revoke_mode
        self.revoke_mechanism = REVOKE_MECHANISMS[revoke_mode]
        self.truncated: dict = {}       # scope -> entries dropped at the last recall

    # ── the file ────────────────────────────────────────────────────────────────────────────────
    def path(self, scope):
        return os.path.join(self.root, _slug(scope) + ".MEMORY.md")

    def _entries(self, scope) -> list:
        p = self.path(scope)
        if not os.path.exists(p):
            return []
        text = open(p, encoding="utf-8").read()
        body = text[len(_HEADER):] if text.startswith(_HEADER) else text
        entries, cur = [], None
        for line in body.split("\n"):
            if line.startswith("- "):
                if cur is not None:
                    entries.append(cur)
                cur = line[2:]
            elif cur is not None and line.startswith("  "):
                cur += "\n" + line[2:]
            elif cur is not None and line == "":
                continue
        if cur is not None:
            entries.append(cur)
        return entries

    @staticmethod
    def _line(note: str) -> str:
        return "- " + str(note).replace("\r\n", "\n").replace("\n", "\n  ") + "\n"

    def _write(self, scope, entries):
        with open(self.path(scope), "w", encoding="utf-8") as f:
            f.write(_HEADER + "".join(self._line(e) for e in entries))

    # ── the interface ─────────────────────────────────────────────────────────────────────────
    def ingest(self, scope, notes):
        p = self.path(scope)
        start = len(self._entries(scope))
        with open(p, "a", encoding="utf-8") as f:
            if start == 0 and os.path.getsize(p) == 0:
                f.write(_HEADER)
            for n in notes:
                f.write(self._line(n))
        return [str(start + i) for i in range(len(notes))]

    def _kept(self, scope):
        """The entries that fit the budget, newest kept, in file order."""
        from ..llm import context_tokens
        entries = self._entries(scope)
        kept, used = [], context_tokens(_HEADER)
        for e in reversed(entries):
            t = context_tokens(self._line(e))
            if kept and used + t > self.budget_tokens:
                break
            if not kept and t > self.budget_tokens:
                break          # a single entry larger than the whole budget is not shown
            kept.append(e)
            used += t
        kept.reverse()
        self.truncated[scope] = len(entries) - len(kept)
        return kept

    def recall(self, scope, query, k):
        return self._kept(scope)

    def context(self, scope, query, k):
        kept = self._kept(scope)
        if not kept:
            return "(no relevant memories found)", 0
        return (_HEADER + "".join(self._line(e) for e in kept)).rstrip("\n"), len(kept)

    def is_empty(self, scope):
        return not self._entries(scope)

    def revoke(self, scope, old_id, old_text, new_text):
        if self.revoke_mode == "append":
            self.ingest(scope, [new_text])
            return "appended"
        entries = self._entries(scope)
        idx = None
        if old_id is not None and str(old_id).isdigit() and int(old_id) < len(entries) \
                and entries[int(old_id)] == old_text:
            idx = int(old_id)
        else:
            idx = next((i for i, e in enumerate(entries) if e == old_text), None)
        if idx is None:
            raise KeyError(f"no entry in {scope!r} reads exactly the old text")
        entries[idx] = new_text
        self._write(scope, entries)
        return "edited"

    def info(self):
        return {"store": "memory_md", "version": self.version, "revoke_mechanism": self.revoke_mechanism,
                "budget_tokens": self.budget_tokens,
                "recall": "the whole file, oldest entry first; query and k ignored; oldest entries dropped "
                          "past budget_tokens",
                "stats": {"scopes_truncated": sum(1 for v in self.truncated.values() if v),
                          "max_entries_dropped": max(self.truncated.values(), default=0)}}
