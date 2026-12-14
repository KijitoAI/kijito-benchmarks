"""Export a set's messages as (session_id, message, role, text) for the Mnemosyne ingest: the same messages,
the same text and the same order that kijito_ingest.py writes.

usage: export_items.py --data DIR --set funes-memory --out items.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import SETS, messages  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--set", default="funes-memory", choices=list(SETS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = chars = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for s, i, m, text in messages(a.data, a.set):
            out.write(json.dumps({"session_id": s, "message": i, "role": m.get("role"), "text": text},
                                 ensure_ascii=False) + "\n")
            n += 1
            chars += len(text)
    print(f"{n} non-empty messages, {chars} chars")


if __name__ == "__main__":
    main()
