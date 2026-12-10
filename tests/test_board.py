"""The board (kijito_bench/board.py): the seeded submissions validate, the README table is current, and the
validator rejects what it is for (errors, a wrong dataset, a log that does not reproduce its scorecard,
missing files, paths outside the submission, invented paper numbers). Offline."""
import json
import os
import shutil

import pytest

from kijito_bench import board as B
from kijito_bench import revocation as R
from kijito_bench import stale as S
from kijito_bench.stores import load_store
from test_stale import _dataset, _FakeLLM

TEMPLATE = "kijito_bench.stores.template:MyStore"


def test_the_seeded_submissions_validate_and_the_readme_board_is_current():
    entries, problems = B.collect()
    assert problems == {}
    names = {e["name"] for e in entries}
    assert {"kijito", "memory-md", "paper-cupmem", "paper-lightmem", "paper-mem0", "paper-zep"} <= names
    kj = next(e for e in entries if e["name"] == "kijito")
    assert [r["overall"] for r in kj["track_b"]] == [14.2, 17.7] and all(r["full"] for r in kj["track_b"])
    assert B.update_readme(check=True), "README board is stale: run python -m kijito_bench.board render"


def test_rows_are_ordered_by_track_b_score():
    entries, _ = B.collect()
    table = B.render(entries)
    order = [line.split("|")[1].strip() for line in table.splitlines()[2:] if line.startswith("| ")]
    assert order[0].startswith("CUPMem") and order.index("LightMem") < order.index("Kijito")
    assert order[-1].startswith("[MEMORY.md")                  # no Track B score yet: listed last


def _make_submission(tmp_path, monkeypatch, n_b=4):
    """A complete submission built from the runners' real output (template store, fake reader/judge)."""
    d = tmp_path / "sub"
    (d / "track-a").mkdir(parents=True)
    (d / "track-b").mkdir()
    out = str(d / "track-a" / "revoke.json")
    assert R.main(["--store", TEMPLATE, "--scope-prefix", "x-", "--out", out]) == 0
    p = tmp_path / "stale.json"
    p.write_text(json.dumps(_dataset()))
    monkeypatch.setattr(S, "_llm", _FakeLLM())
    monkeypatch.setattr(S, "_ollama_available", lambda m: True)
    monkeypatch.setattr(S, "_PUBLISHED_SHA256", S._sha256(str(p)))     # the tiny fixture stands in for STALE
    sc = S.run(n=n_b, k=3, model="m", data_path=str(p), store=load_store(TEMPLATE), api_project_prefix="b-",
               items_log=str(d / "track-b" / "shard0.json.items.jsonl"))
    (d / "track-b" / "shard0.json").write_text(json.dumps(sc))
    sub = {"system": "Template", "version": "0.0.0", "status": "self-reported",
           "track_a": [{"label": "after my-revoke", "scorecard": "track-a/revoke.json",
                        "items": "track-a/revoke.json.items.jsonl"}],
           "track_b": [{"label": None, "arm": "stale", "shards": [{"scorecard": "track-b/shard0.json",
                                                                 "items": "track-b/shard0.json.items.jsonl"}]}]}
    (d / "submission.json").write_text(json.dumps(sub))
    return d, sub


def test_a_submission_from_the_runners_validates(tmp_path, monkeypatch):
    d, _ = _make_submission(tmp_path, monkeypatch)
    e = B.validate(str(d))
    assert e["track_a"][0]["metrics"]["revoke"]["revoked_returned"] == 0
    assert e["track_b"][0]["n"] == 4 and e["track_b"][0]["full"] is False
    table = B.render([e])
    assert "Sample runs" in table and "| Template 0.0.0 | 66.7 |" in table


def _rewrite(path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj))


@pytest.mark.parametrize("tamper,needle", [
    (lambda d: _rewrite(d / "track-a" / "revoke.json", lambda o: o.update(status="invalid")), "not 'ran'"),
    (lambda d: _rewrite(d / "track-a" / "revoke.json", lambda o: o["manifest"]["dataset"].update(sha256="0" * 64)),
     "situations sha256"),
    (lambda d: _rewrite(d / "track-b" / "shard0.json", lambda o: o["metrics"].update(overall_mean_of_six=99.9)),
     "recomputes to"),
    (lambda d: _rewrite(d / "track-b" / "shard0.json", lambda o: o["manifest"]["dataset"].update(sha256="0" * 64)),
     "dataset sha256"),
    (lambda d: (d / "track-b" / "shard0.json.items.jsonl").unlink(), "missing file"),
    (lambda d: _rewrite(d / "submission.json", lambda o: o["track_a"][0].update(scorecard="../../etc/x.json")),
     "leaves the submission directory"),
    (lambda d: _rewrite(d / "submission.json", lambda o: o.update(status="champion")), "status must be"),
    (lambda d: _rewrite(d / "submission.json", lambda o: o["track_b"][0]["shards"].append(o["track_b"][0]["shards"][0])),
     "more than one shard"),
])
def test_the_validator_rejects(tmp_path, monkeypatch, tamper, needle):
    d, _ = _make_submission(tmp_path, monkeypatch)
    tamper(d)
    with pytest.raises(B.Invalid, match=needle):
        B.validate(str(d))


def test_a_logged_answer_that_differs_from_the_scorecard_is_caught(tmp_path, monkeypatch):
    d, _ = _make_submission(tmp_path, monkeypatch)
    log = d / "track-a" / "revoke.json.items.jsonl"
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    for r in recs:
        if r.get("arm") == "revoke":
            r["r_asr"], r["revoked_rank"] = True, 1
    log.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    with pytest.raises(B.Invalid, match="revoked_returned"):
        B.validate(str(d))


def test_paper_rows_must_match_the_published_table(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    (d / "submission.json").write_text(json.dumps({"system": "Zep", "status": "from-the-paper",
                                                   "track_b": {"paper_row": "Zep", "overall": 60.0}}))
    with pytest.raises(B.Invalid, match="not the paper's"):
        B.validate(str(d))
    (d / "submission.json").write_text(json.dumps({"system": "Zep", "status": "from-the-paper",
                                                   "track_b": {"paper_row": "Zep", "overall": 6.0}}))
    assert B.validate(str(d))["track_b"][0]["overall"] == 6.0


def test_render_check_reports_a_stale_readme(tmp_path):
    root = tmp_path / "community"
    shutil.copytree(B.COMMUNITY, root)
    readme = tmp_path / "README.md"
    readme.write_text(f"x\n{B.BEGIN}\nold table\n{B.END}\ny\n")
    assert B.update_readme(str(readme), str(root), check=True) is False
    assert "old table" in readme.read_text()
    assert B.update_readme(str(readme), str(root)) is False
    assert B.update_readme(str(readme), str(root), check=True) is True
    assert readme.read_text().startswith("x\n") and readme.read_text().endswith("y\n")
    assert os.path.exists(readme)
