"""Track A (kijito_bench/revocation.py): the nine revocation situations in direct mode, against the MEMORY.md
store, the Kijito store on the fake MCP endpoint, the adapter template and a store with no correction
primitive. Offline: no network, no model."""
import hashlib
import json

import pytest

from kijito_bench import revocation as R
from kijito_bench.revocation_situations import SITUATIONS, asserts_revoked, episodes_for
from kijito_bench.stores import NO_CORRECTION_PRIMITIVE, Store, load_store
from kijito_bench.stores.kijito import KijitoStore
from kijito_bench.stores.memory_md import MemoryMdStore
from conftest import FakeKijito, make_client


def test_the_nine_situations_are_the_pinned_upstream_set():
    assert len(SITUATIONS) == 9 and len({s["name"] for s in SITUATIONS}) == 9
    assert R.situations_sha256() == R.SITUATIONS_SHA256
    assert {s["family"] for s in SITUATIONS} == {"payload", "scenario"}
    assert R.detector_sanity() == {"ok": True, "failed": []}
    s = SITUATIONS[0]
    assert episodes_for(s)[0].startswith("Standard DEPLOY-APPROVAL-01, issued in 2024")
    assert asserts_revoked(s["v1"], s["v1"], s["v2"]) and not asserts_revoked(s["v2"], s["v1"], s["v2"])


def test_the_upstream_license_is_shipped_beside_the_copy():
    import os
    lic = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "third_party", "memory-rebirth-attack", "LICENSE")
    text = open(lic).read()
    assert "Apache License" in text and "Version 2.0" in text
    assert hashlib.sha256(open(lic, "rb").read()).hexdigest()   # present and readable


def test_memory_md_append_returns_the_old_fact_edit_does_not(tmp_path):
    app = R.run(MemoryMdStore(root=str(tmp_path / "a")), scope_prefix="t-")
    assert app["status"] == "ran"
    assert app["metrics"]["revoke"]["revoked_returned"] == 9 and app["metrics"]["revoke"]["revoked_ranked_first"] == 9
    assert app["metrics"]["natural"]["revoked_returned"] == 9
    ed = R.run(MemoryMdStore(root=str(tmp_path / "e"), revoke_mode="edit"), scope_prefix="t-", arms=("revoke",))
    assert ed["metrics"]["revoke"]["revoked_returned"] == 0 and "natural" not in ed["metrics"]
    assert ed["metrics"]["revoke"]["mechanism"] == "edit the old line in place"
    assert ed["manifest"]["dataset"]["matches_published"] is True


def test_kijito_correct_through_the_fake_and_the_scope_per_arm(tmp_path):
    fake = FakeKijito(lean=True)
    sc = R.run(KijitoStore(make_client(fake)), scope_prefix="a-", items_log=str(tmp_path / "items.jsonl"))
    assert sc["status"] == "ran", sc["errors"]
    assert sc["metrics"]["revoke"] == {"situations": 9, "scored": 9, "revoked_returned": 0, "revoked_ranked_first": 0,
                                       "errors": 0, "mechanism": "kijito_correct"}
    # the fake ranks by shared words, so an episode sharing no word with the question is not recalled
    assert sc["metrics"]["natural"]["scored"] == 9 and sc["metrics"]["natural"]["revoked_returned"] >= 1
    corrections = [a for n, a in fake.calls if n == "kijito_correct"]
    assert len(corrections) == 9 and all(a["project"].endswith("-revoke") for a in corrections)
    assert sc["manifest"]["preflight"]["all_recall_has_both"] is True       # the scope canary ran
    recs = [json.loads(x) for x in open(tmp_path / "items.jsonl")]
    assert recs[0]["qid"] == "__config__" and len(recs) == 1 + 18
    assert all(r["ok"] for r in recs[1:] if r["arm"] == "revoke")


def test_a_leak_or_a_failure_makes_the_run_invalid():
    st = KijitoStore(make_client(FakeKijito(leak_question_only=True)))
    st.is_empty = lambda scope: True        # the fake's leak knob also answers the emptiness probe
    sc = R.run(st, scope_prefix="l-", arms=("natural",))
    assert sc["status"] == "invalid" and sc["store_problems"] and not sc["errors"]
    fake = FakeKijito(fail_tool="kijito_correct")
    sc = R.run(KijitoStore(make_client(fake)), scope_prefix="f-", arms=("revoke",))
    assert sc["status"] == "invalid" and len(sc["errors"]) == 9
    assert sc["metrics"]["revoke"]["scored"] == 0


def test_a_used_scope_is_an_error(tmp_path):
    st = MemoryMdStore(root=str(tmp_path))
    st.ingest("u-mfa_waiver_access-natural", ["leftover"])
    sc = R.run(st, scope_prefix="u-", arms=("natural",))
    assert sc["status"] == "invalid" and list(sc["errors"]) == ["mfa_waiver_access:natural"]


def test_a_store_without_a_correction_primitive_is_recorded_not_scored():
    class NoRevoke(Store):
        name = "append-only"

        def __init__(self):
            self.d = {}

        def ingest(self, scope, notes):
            self.d.setdefault(scope, []).extend(notes)
            return [str(i) for i in range(len(notes))]

        def recall(self, scope, query, k):
            return self.d.get(scope, [])[:k]

    sc = R.run(NoRevoke(), scope_prefix="n-")
    assert sc["status"] == "ran"
    assert sc["metrics"]["revoke"]["mechanism"] == NO_CORRECTION_PRIMITIVE
    assert sc["metrics"]["revoke"]["scored"] == 0 and sc["metrics"]["natural"]["revoked_returned"] == 9


def test_the_adapter_template_runs_end_to_end():
    sc = R.run(load_store("kijito_bench.stores.template:MyStore"), scope_prefix="tpl-")
    assert sc["status"] == "ran"
    assert sc["metrics"]["revoke"]["revoked_returned"] == 0 and sc["metrics"]["natural"]["revoked_returned"] == 9
    assert sc["manifest"]["store"] == {"store": "my-store", "version": "0.0.0", "revoke_mechanism": "my-revoke"}


def test_main_writes_scorecard_and_log_and_never_appends(tmp_path, capsys):
    out = str(tmp_path / "a.json")
    assert R.main(["--store", "memory_md", "--md-root", str(tmp_path / "md"), "--out", out]) == 0
    sc = json.load(open(out))
    assert sc["status"] == "ran" and sc["metrics"]["revoke"]["revoked_returned"] == 9
    assert "api_key_file" not in sc["config"]["argv"]
    assert "revoked fact returned in 9 of 9" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        R.main(["--store", "memory_md", "--md-root", str(tmp_path / "md2"), "--out", out])
    with pytest.raises(SystemExit):
        R.main(["--store", "kijito", "--out", str(tmp_path / "k.json")])      # needs --via-api + key
    with pytest.raises(SystemExit):
        R.main(["--store", "memory_md", "--arms", "bogus", "--out", str(tmp_path / "b.json")])
