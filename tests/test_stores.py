"""The store interface (kijito_bench/stores): the MEMORY.md baseline, the Kijito store against the fake MCP
endpoint, the adapter template end to end, and the STALE arms through --store. Offline: fake stores, fake
models, no network."""
import hashlib
import json
import secrets

import pytest

from kijito_bench import stale as S
from kijito_bench import stale_agent as A
from kijito_bench.stores import (NO_CORRECTION_PRIMITIVE, Store, load_store, render_notes, store_fingerprint,
                                 store_info)
from kijito_bench.stores.kijito import KijitoStore
from kijito_bench.stores.memory_md import MemoryMdStore
from kijito_bench.stores.template import MyStore
from conftest import FakeKijito, make_client
from test_stale import _dataset, _FakeLLM
from test_stale_agent import _AgentLLM

TEMPLATE = "kijito_bench.stores.template:MyStore"


# ── MEMORY.md ────────────────────────────────────────────────────────────────────────────────────

def test_memory_md_is_one_file_per_scope_loaded_whole(tmp_path):
    st = MemoryMdStore(root=str(tmp_path))
    assert st.is_empty("a") and st.recall("a", "q", 5) == []
    assert st.ingest("a", ["first note", "second\nwith a second line", "- looks like a bullet"]) == ["0", "1", "2"]
    st.ingest("b", ["other scope"])
    assert st.recall("a", "anything at all", 1) == ["first note", "second\nwith a second line",
                                                    "- looks like a bullet"]        # query and k ignored
    text, n = st.context("a", "q", 1)
    assert n == 3 and text == open(st.path("a")).read().rstrip("\n")
    assert text.startswith("# MEMORY.md\n\n- first note\n- second\n  with a second line\n")
    assert st.recall("b", "q", 5) == ["other scope"] and not st.is_empty("a")
    assert st.context("empty", "q", 5) == ("(no relevant memories found)", 0)


def test_memory_md_drops_the_oldest_entries_past_the_budget(tmp_path, monkeypatch):
    from kijito_bench import llm
    monkeypatch.setattr(llm, "context_tokens", lambda text: len(text.split()))
    st = MemoryMdStore(root=str(tmp_path), budget_tokens=10)
    st.ingest("s", [f"note number {i}" for i in range(6)])        # "- note number i\n" = 4 words each
    assert st.recall("s", "q", 3) == ["note number 4", "note number 5"]
    assert st.truncated["s"] == 4 and st.info()["stats"]["max_entries_dropped"] == 4
    assert "stats" not in json.loads(store_fingerprint(st))


def test_memory_md_revoke_append_keeps_the_old_line_edit_replaces_it(tmp_path):
    app = MemoryMdStore(root=str(tmp_path / "a"))
    ids = app.ingest("s", ["the limit is 1000", "unrelated"])
    app.revoke("s", ids[0], "the limit is 1000", "the limit is 10")
    assert app.recall("s", "q", 9) == ["the limit is 1000", "unrelated", "the limit is 10"]
    ed = MemoryMdStore(root=str(tmp_path / "e"), revoke_mode="edit")
    ids = ed.ingest("s", ["the limit is 1000", "unrelated"])
    ed.revoke("s", ids[0], "the limit is 1000", "the limit is 10")
    assert ed.recall("s", "q", 9) == ["the limit is 10", "unrelated"]
    assert app.info()["revoke_mechanism"] != ed.info()["revoke_mechanism"]
    with pytest.raises(KeyError):
        ed.revoke("s", "7", "never written", "x")
    with pytest.raises(ValueError):
        MemoryMdStore(root=str(tmp_path), revoke_mode="delete")


def test_load_store_names_and_module_class(tmp_path):
    assert isinstance(load_store("memory_md", md_root=str(tmp_path)), MemoryMdStore)
    st = load_store(TEMPLATE, anything="ignored")
    assert isinstance(st, MyStore) and store_info(st)["store"] == "my-store"
    with pytest.raises(ValueError):
        load_store("not-a-store")


def test_a_store_without_a_correction_primitive_says_so():
    class Bare(Store):
        name = "bare"
    info = Bare().info()
    assert info["revoke_mechanism"] == NO_CORRECTION_PRIMITIVE
    with pytest.raises(NotImplementedError):
        Bare().revoke("s", "0", "a", "b")
    assert render_notes([]) == "(no relevant memories found)" and render_notes(["a", "b"]) == "- a\n- b"


# ── Kijito ───────────────────────────────────────────────────────────────────────────────────────

def test_kijito_store_ingest_recall_and_correct_through_mcp():
    fake = FakeKijito(lean=True)
    st = KijitoStore(make_client(fake))
    ids = st.ingest("p1", ["the deploy rule needs one reviewer", "lunch is at noon"])
    assert ids == ["1", "2"]
    assert st.recall("p1", "deploy rule reviewer", 10)[0] == "the deploy rule needs one reviewer"
    text, n = st.context("p1", "deploy rule reviewer", 10)
    assert text.startswith("Found ") and n == 1
    st.revoke("p1", ids[0], "the deploy rule needs one reviewer", "the deploy rule needs two reviewers")
    assert ("kijito_correct", {"original_id": 1, "content": "the deploy rule needs two reviewers",
                               "project": "p1"}) in fake.calls
    assert st.recall("p1", "deploy rule reviewer", 10) == ["the deploy rule needs two reviewers"]
    assert st.problems() == {} and st.is_empty("p2")
    st.ingest("p3", ["anything at all"])           # the fake ranks by shared words; the engine by meaning
    assert not st.is_empty("p3")


def test_kijito_store_fade_and_update_modes():
    fake = FakeKijito()
    fade = KijitoStore(make_client(fake), revoke_mode="fade")
    ids = fade.ingest("f", ["old fact here"])
    fade.revoke("f", ids[0], "old fact here", "new fact here")
    assert fade.recall("f", "fact here", 10) == ["new fact here"]
    upd = KijitoStore(make_client(fake), revoke_mode="update")
    ids = upd.ingest("u", ["old fact there"])
    upd.revoke("u", ids[0], "old fact there", "new fact there")
    assert ("kijito_update", {"id": int(ids[0]), "content": "new fact there"}) in fake.calls
    assert upd.recall("u", "fact there", 10) == ["new fact there"]
    with pytest.raises(ValueError):
        KijitoStore(make_client(fake), revoke_mode="delete")


def test_kijito_store_reports_a_cross_project_leak():
    fake = FakeKijito(leak_question_only=True)
    st = KijitoStore(make_client(fake))
    st.ingest("a", ["alpha note"])
    st.ingest("b", ["beta note"])
    st.recall("a", "alpha note", 10)
    assert st.problems() and "leak:a" in st.problems()


def test_kijito_store_preflight_runs_the_scope_canary():
    assert KijitoStore(make_client(FakeKijito())).preflight("x-")["all_recall_has_both"] is True
    with pytest.raises(Exception, match="canary FAILED"):
        KijitoStore(make_client(FakeKijito(leak_projects=True))).preflight("x-")


# ── the Kijito STALE paths did not change (call sequences pinned against the pre-store harness) ────
# The pins were computed by running the same fixtures through the harness as it was before the store
# interface (git main 2c0bfcb) and through this tree: both gave the same sha256 over every MCP tools/call
# (name + arguments) and every reader / judge / ingest-agent prompt.

PIN_AGENT_ON = "cbfcd5747574196cc8e4d7cb30271016f74bf87c2a8c24c9e9f664f4ca104d23"
PIN_AGENT_OFF = "5f509c76b8a3c04d94329a61f1df2e97f6dbf4f5cb591cce6e84acab6ff39a86"
PIN_RAW = "965d7c21b7d85ea564e14bd89c197e7a8bcfc4413ed3ca41cff812ebba2c781a"


def _calls_sha(fake, llm):
    return hashlib.sha256(json.dumps([fake.calls, [[c["model"], c["system"], c["prompt"]] for c in llm.calls]]
                                     ).encode()).hexdigest()


@pytest.mark.parametrize("hints,pin", [("on", PIN_AGENT_ON), ("off", PIN_AGENT_OFF)])
def test_stale_agent_kijito_calls_are_unchanged(monkeypatch, tmp_path, hints, pin):
    llm = _AgentLLM()
    monkeypatch.setattr(A, "_llm", llm)
    monkeypatch.setattr(S, "_llm", llm)
    data = _dataset()
    monkeypatch.setattr(S, "load_dataset", lambda data_path=None: (data, "stale.json", "sha"))
    fake = FakeKijito(hints=True)
    monkeypatch.setattr(A, "KijitoMCPClient", lambda base, k: make_client(fake))
    key = tmp_path / "key"
    key.write_text("kjt_test\n")
    key.chmod(0o600)
    A.main(["--api-key-file", str(key), "--n", "4", "--project-prefix", "pre-", "--mode", "both", "--hints", hints,
            "--distill-cache", str(tmp_path / "distill.jsonl"), "--out", str(tmp_path / "out.json")])
    assert _calls_sha(fake, llm) == pin
    sc = json.load(open(tmp_path / "out.json"))
    assert sc["status"] == "ran" and sc["store"]["store"] == "kijito" and sc["manifest"]["store"]["store"] == "kijito"
    assert sc["manifest"]["dataset"]["sha256"] == "sha"


def test_stale_raw_kijito_calls_are_unchanged(monkeypatch, tmp_path):
    monkeypatch.setattr(secrets, "token_bytes", lambda n: bytes(range(n)))
    llm = _FakeLLM()
    monkeypatch.setattr(S, "_llm", llm)
    monkeypatch.setattr(S, "_ollama_available", lambda model: True)
    p = tmp_path / "s.json"
    p.write_text(json.dumps(_dataset()))
    fake = FakeKijito(lean=True)
    sc = S.run(n=4, k=3, model="m", data_path=str(p), _api_client=make_client(fake), api_project_prefix="raw-")
    assert sc["status"] == "ran" and _calls_sha(fake, llm) == PIN_RAW
    assert sc["manifest"]["store"]["store"] == "kijito" and sc["config"]["arm"] == "kijito"


# ── STALE through other stores ───────────────────────────────────────────────────────────────────

@pytest.fixture
def stale_llm(monkeypatch):
    f = _FakeLLM()
    monkeypatch.setattr(S, "_llm", f)
    monkeypatch.setattr(S, "_ollama_available", lambda model: True)
    return f


def test_stale_raw_through_memory_md_shows_the_reader_the_whole_file(tmp_path, stale_llm):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(_dataset()))
    st = MemoryMdStore(root=str(tmp_path / "md"))
    cache = str(tmp_path / "ctx.jsonl")
    sc = S.run(n=2, k=3, model="m", data_path=str(p), store=st, api_project_prefix="md-", context_cache=cache,
               items_log=str(tmp_path / "items.jsonl"))
    assert sc["status"] == "ran", sc
    assert sc["config"]["arm"] == "memory_md" and sc["manifest"]["store"]["store"] == "memory_md"
    assert "kijito_arm" not in sc["manifest"]
    readers = [c["prompt"] for c in stale_llm.calls if c["system"] != S.JUDGE_SYSTEM]
    first = [r for r in readers if "Seattle?" in r][0]
    assert "# MEMORY.md\n\n- [2024-01-01 10:00] user: Can you suggest a pasta recipe number 0?" in first
    assert "- [2024-08-01 09:00] user: I just settled into my new apartment in Austin." in first
    recs = [json.loads(x) for x in open(tmp_path / "items.jsonl")][1:]
    assert {r["arm"] for r in recs} == {"memory_md"} and all(r["n_ctx"]["dim1"] == 7 for r in recs)
    # a second run replays the cached contexts: no ingest (the scopes already hold the files)
    sc2 = S.run(n=2, k=3, model="m", data_path=str(p), store=st, api_project_prefix="md-", context_cache=cache)
    assert sc2["status"] == "ran" and sc2["manifest"]["context_cache"]["hits"] == 6


def test_stale_raw_refuses_kijito_only_options_for_another_store(tmp_path, stale_llm):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(_dataset()))
    st = MemoryMdStore(root=str(tmp_path / "md"))
    assert S.run(n=2, model="m", data_path=str(p), store=st, blind=True)["status"] == "skipped"
    assert S.run(n=2, model="m", data_path=str(p), store=st, ctx_order="chrono")["status"] == "skipped"


def test_stale_raw_a_used_scope_is_an_error(tmp_path, stale_llm):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(_dataset()))
    st = MemoryMdStore(root=str(tmp_path / "md"))
    st.ingest("md-u1", ["leftover"])
    sc = S.run(n=4, model="m", data_path=str(p), store=st, api_project_prefix="md-")
    assert sc["status"] == "invalid" and [r["uid"] for r in sc["items"] if r["error"]] == ["u1"]


def test_stale_main_store_flag(tmp_path, stale_llm, monkeypatch):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(_dataset()))
    out = tmp_path / "sc.json"
    rc = S.main(["--store", "memory_md", "--md-root", str(tmp_path / "md"), "--n", "2", "--k", "3",
                 "--data-path", str(p), "--api-project-prefix", "m-", "--out", str(out)])
    sc = json.load(open(out))
    assert rc == 0 and sc["manifest"]["store"]["budget_tokens"] == 100_000
    with pytest.raises(SystemExit):
        S.main(["--n", "2", "--data-path", str(p)])                      # kijito still needs its key


def _agent_env(monkeypatch, tmp_path):
    llm = _AgentLLM()
    monkeypatch.setattr(A, "_llm", llm)
    monkeypatch.setattr(S, "_llm", llm)
    data = _dataset()
    monkeypatch.setattr(S, "load_dataset", lambda data_path=None: (data, "stale.json", "sha"))
    return llm


def test_stale_agent_through_memory_md_and_the_template(monkeypatch, tmp_path):
    llm = _agent_env(monkeypatch, tmp_path)
    out = str(tmp_path / "md.json")
    A.main(["--store", "memory_md", "--md-root", str(tmp_path / "md"), "--n", "2", "--project-prefix", "pre-",
            "--mode", "curated", "--hints", "off", "--distill-cache", str(tmp_path / "d.jsonl"), "--out", out])
    sc = json.load(open(out))
    assert sc["status"] == "ran" and sc["server_commit"] is None and sc["store"]["store"] == "memory_md"
    readers = [c for c in llm.calls if c["system"] in (S._READER_SYSTEM["dim1"], S._READER_SYSTEM["dim3"])]
    assert readers and all("# MEMORY.md\n\n- [2024-01-01] fact one about this session" in c["prompt"] for c in readers)
    ctx = [json.loads(x) for x in open(out + ".ctx.jsonl")]
    assert all(c["n"] == 8 for c in ctx)
    items = [json.loads(x) for x in open(out + ".items.jsonl")]
    assert {r["arm"] for r in items} == {"memory_md"}
    # the adapter template, end to end through the same arm
    out2 = str(tmp_path / "tpl.json")
    A.main(["--store", TEMPLATE, "--n", "2", "--project-prefix", "t-", "--mode", "curated", "--hints", "off",
            "--distill-cache", str(tmp_path / "d.jsonl"), "--out", out2])
    sc2 = json.load(open(out2))
    assert sc2["status"] == "ran" and sc2["store"]["store"] == "my-store" and sc2["metrics"]["n_scored"] == 2


def test_stale_agent_hints_on_needs_a_store_with_hints(monkeypatch, tmp_path):
    _agent_env(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        A.main(["--store", "memory_md", "--n", "2", "--project-prefix", "pre-", "--mode", "curated",
                "--distill-cache", str(tmp_path / "d.jsonl"), "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):
        A.main(["--n", "2", "--project-prefix", "pre-", "--distill-cache", str(tmp_path / "d.jsonl"),
                "--out", str(tmp_path / "x.json")])             # kijito without --api-key-file


def test_stale_raw_through_the_template(tmp_path, stale_llm):
    p = tmp_path / "s.json"
    p.write_text(json.dumps(_dataset()))
    sc = S.run(n=4, k=3, model="m", data_path=str(p), store=load_store(TEMPLATE), api_project_prefix="t-")
    assert sc["status"] == "ran" and sc["config"]["arm"] == "my-store"
    assert sc["metrics"]["n_scored"] == 4 and sc["manifest"]["store"]["version"] == "0.0.0"
