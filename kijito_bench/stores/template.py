"""ADAPTER TEMPLATE: copy this file, fill in the four marked methods, and run any track with
`--store yourpackage.yourmodule:MyStore`. tests/test_stores.py runs this template end to end against an
in-memory dict, so the skeleton itself is known to work.

Rules the runners rely on (see kijito_bench/stores/__init__.py for the full contract):
- A scope is one test unit (a STALE scenario, a revocation situation). Never return a memory from
  another scope.
- ingest() returns one id (a string) per stored item, in order.
- recall() returns text, best first. Return what your system would really hand an agent; do not
  filter on anything the runner did not give you.
- revoke() is your system's own "that is no longer true" operation. If it has none, delete the method
  and leave revoke_mechanism = None: the revocation track then reports "no correction primitive".
- Constructor options arrive as keyword arguments; accept **options and ignore what you do not use.
"""
from kijito_bench.stores import Store


class MyStore(Store):
    name = "my-store"                  # shown on the board
    version = "0.0.0"                  # your system's version, as run
    revoke_mechanism = "my-revoke"     # what revoke() does, in a few words; None if there is none

    def __init__(self, **options):
        self.db = {}                   # FILL IN: connect to your memory system here

    def ingest(self, scope, notes):
        # FILL IN: write each note into `scope`; return their ids as strings.
        ids = []
        for note in notes:
            self.db.setdefault(scope, []).append({"text": note, "live": True})
            ids.append(str(len(self.db[scope]) - 1))
        return ids

    def recall(self, scope, query, k):
        # FILL IN: your system's search, limited to `scope`, best first, at most k results.
        words = set(query.lower().split())
        live = [m["text"] for m in self.db.get(scope, []) if m["live"]]
        live.sort(key=lambda t: -len(words & set(t.lower().split())))
        return live[:k]

    def revoke(self, scope, old_id, old_text, new_text):
        # FILL IN: mark old_id as no longer true and store new_text (or delete this method).
        self.db[scope][int(old_id)]["live"] = False
        self.ingest(scope, [new_text])

    def info(self):
        return {"store": self.name, "version": self.version, "revoke_mechanism": self.revoke_mechanism}
