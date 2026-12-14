"""Shared helpers for the recall-eval scripts: set names, file locations and message text.

A set is named as the dataset's baseline.py names it: `funes-memory` or `sharegpt-en`.
"""
import json
import os

import pyarrow.parquet as pq

SETS = {
    # set: (directory, session list, traces, questions)
    "funes-memory": ("funes-memory", "sessions.jsonl", "traces.parquet", "questions.jsonl"),
    "sharegpt-en": ("sharegpt", "sessions-en.jsonl", "traces-en.parquet", "questions-en.jsonl"),
}


def paths(data, name):
    d, sessions, traces, questions = SETS[name]
    return (os.path.join(data, d, sessions), os.path.join(data, d, traces), os.path.join(data, d, questions))


def text_of(message):
    """A message's text exactly as the dataset's baseline.py builds it: reasoning, content, tool calls."""
    parts = [message.get("reasoning_content"), message.get("content")]
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        parts += [function.get("name"), function.get("arguments")]
    return "\n".join(p if isinstance(p, str) else json.dumps(p, ensure_ascii=False) for p in parts if p)


def messages(data, name, strip=True, file_order=False):
    """Every non-empty message of the set's listed sessions, in list order then message order, as
    (session_id, position, message dict, text). With strip (the Kijito and Mnemosyne ingests), a message
    whose text is only whitespace is skipped; without it (BM25, as in baseline.py), only an empty one.
    file_order walks the sessions in the parquet file's order instead of the list's, as baseline.py indexes
    them; BM25 breaks score ties by insertion order, so this keeps its hits identical to the card's."""
    sessions_file, traces_file, _ = paths(data, name)
    listed = [json.loads(line)["session_id"] for line in open(sessions_file, encoding="utf-8") if line.strip()]
    table = pq.read_table(traces_file, columns=["session_id", "messages"])
    wanted = set(listed)
    by_id = {s: ms for s, ms in zip(table.column("session_id").to_pylist(), table.column("messages").to_pylist())
             if s in wanted}
    if len(by_id) != len(listed):
        raise SystemExit(f"{traces_file}: holds {len(by_id)} of the {len(listed)} listed sessions")
    order = [s for s in table.column("session_id").to_pylist() if s in wanted] if file_order else listed
    for s in order:
        for i, raw in enumerate(by_id[s]):
            m = json.loads(raw)
            text = text_of(m)
            if (text.strip() if strip else text):
                yield s, i, m, text


def read_key(path):
    """An API key from a file only its owner can read (None when no file is given)."""
    if not path:
        return None
    if os.stat(path).st_mode & 0o077:
        raise SystemExit(f"{path}: readable by group or others; chmod 600 it")
    return open(path, encoding="utf-8").read().strip()
