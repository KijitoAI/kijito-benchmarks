"""The store interface: what a memory system has to implement to be measured by this harness.

The "Does it stay true?" tracks (STALE through `kijito_bench.stale` / `kijito_bench.stale_agent`, and the
revocation situations through `kijito_bench.revocation`) talk to a memory system only through these
methods, so the same runner measures Kijito, a plain MEMORY.md file, or your own store.

A store keeps memories in SCOPES. A scope is a name the runner chooses (one per STALE scenario, one per
revocation situation); memories written to one scope must never be returned for another.

Required:
    ingest(scope, notes) -> list[str]
        Store every note (a string) in the scope, in order. Return an id per stored item, as strings.
    recall(scope, query, k) -> list[str]
        The memories the store would hand an agent for `query`, best first, as text. `k` is the budget
        the protocol asks for; a store that always returns everything (a notes file) may ignore it.

Optional (the base class has a default for each):
    context(scope, query, k) -> (text, n)
        The text the READER model sees as the retrieved memory, and how many memories it holds.
        Default: recall() rendered as '- <memory>' lines.
    revoke(scope, old_id, old_text, new_text)
        The store's own way to say "old_text is no longer true; new_text is". `old_id` is the id
        ingest() returned for it. Set `revoke_mechanism` to a short name for what it does. A store
        with no correction primitive leaves revoke_mechanism = None; the revocation track then
        records "no correction primitive" for it instead of a score.
    is_empty(scope) -> bool
        True when the scope holds nothing yet (runners refuse to write into a used scope).
    preflight(scope_prefix) -> dict | None
        Run once before the first write (Kijito: a scope-isolation canary). Raise to refuse the run.
    problems() -> dict
        Integrity problems seen during the run (Kijito: memories recalled from another scope). Any
        entry marks the run invalid.
    info() -> dict
        Recorded in every manifest: at least {"store", "version"}. Everything except a "stats" entry
        (counters observed during the run) also keys the context cache, so put every setting that
        changes what recall returns here.

`load_store("kijito" | "memory_md" | "package.module:ClassName", **options)` builds one. A class named
with module:Class is constructed as Class(**options) with the options the runner passes (see
`store_options` below), and must accept and ignore options it does not use.

See kijito_bench/stores/template.py for a ready-to-copy adapter skeleton.
"""
from __future__ import annotations

import importlib

NO_CORRECTION_PRIMITIVE = "no correction primitive"


class NoCorrectionPrimitive(NotImplementedError):
    """The store has no way to mark a memory as no longer true."""


class Store:
    """Base class for a memory store under test. Subclass it and implement ingest() and recall()."""
    name = "store"
    version = None
    #: a short name for what revoke() does (recorded per result); None = no correction primitive
    revoke_mechanism = None
    #: True only for a store whose write reply names older memories a new one may update (Kijito);
    #: such a store also implements ingest_with_hints(scope, notes) and link_supersedes(...)
    update_hints = False

    def ingest(self, scope: str, notes: list) -> list:
        raise NotImplementedError

    def recall(self, scope: str, query: str, k: int) -> list:
        raise NotImplementedError

    def context(self, scope: str, query: str, k: int):
        notes = self.recall(scope, query, k)
        return render_notes(notes), len(notes)

    def revoke(self, scope: str, old_id: str, old_text: str, new_text: str) -> None:
        raise NoCorrectionPrimitive(f"{self.name} has {NO_CORRECTION_PRIMITIVE}")

    def is_empty(self, scope: str) -> bool:
        return not self.recall(scope, "anything", 1)

    def preflight(self, scope_prefix: str):
        return None

    def problems(self) -> dict:
        return {}

    def info(self) -> dict:
        return {"store": self.name, "version": self.version,
                "revoke_mechanism": self.revoke_mechanism or NO_CORRECTION_PRIMITIVE}

    def close(self) -> None:
        pass


def render_notes(notes) -> str:
    """Retrieved memories as the reader's history block: one '- <memory>' line each, in the order given
    (the same rendering the STALE harness uses for parsed memory bodies)."""
    return "\n".join(f"- {n}" for n in (notes or [])) or "(no relevant memories found)"


def load_store(spec: str, **options):
    """A Store from a --store value: 'kijito', 'memory_md', or 'package.module:ClassName'."""
    spec = (spec or "").strip()
    if spec == "kijito":
        from .kijito import KijitoStore
        return KijitoStore.from_options(**options)
    if spec in ("memory_md", "memory-md"):
        from .memory_md import MemoryMdStore
        return MemoryMdStore(**options)
    if ":" not in spec:
        raise ValueError(f"--store must be kijito, memory_md or package.module:ClassName (got {spec!r})")
    mod, _, cls = spec.partition(":")
    klass = getattr(importlib.import_module(mod), cls)
    store = klass(**options)
    for meth in ("ingest", "recall"):
        if not callable(getattr(store, meth, None)):
            raise TypeError(f"{spec} has no {meth}() method")
    return store


def is_kijito(store) -> bool:
    return getattr(store, "name", None) == "kijito"


def store_info(store) -> dict:
    """info() of any store object, also one that does not subclass Store."""
    if callable(getattr(store, "info", None)):
        return dict(store.info())
    return {"store": getattr(store, "name", type(store).__name__), "version": getattr(store, "version", None),
            "revoke_mechanism": getattr(store, "revoke_mechanism", None) or NO_CORRECTION_PRIMITIVE}


def store_context(store, scope, query, k):
    """(text, n) through context() when the store has it, else recall() rendered as note lines."""
    if callable(getattr(store, "context", None)):
        return store.context(scope, query, k)
    notes = store.recall(scope, query, k)
    return render_notes(notes), len(notes)


def store_is_empty(store, scope) -> bool:
    if callable(getattr(store, "is_empty", None)):
        return store.is_empty(scope)
    return not store.recall(scope, "anything", 1)


def store_problems(store) -> dict:
    return dict(store.problems()) if callable(getattr(store, "problems", None)) else {}


def store_preflight(store, prefix):
    return store.preflight(prefix) if callable(getattr(store, "preflight", None)) else None


def store_fingerprint(store) -> str:
    """A stable text naming the store and every setting that changes what it returns (info() without
    its run-time "stats"); keys the context cache and the resume sentinel."""
    import json
    info = {k: v for k, v in store_info(store).items() if k != "stats"}
    return json.dumps(info, sort_keys=True, default=str)
