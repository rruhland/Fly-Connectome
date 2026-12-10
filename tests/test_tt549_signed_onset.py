import numpy as np
from scripts.experimental import tt549_signed_onset as T
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_fixed_native_witness_modifies_only_causal_onset():
    r=_read(T.ROOT/"fixed-scope.json")
    assert r["protocol_sha256"]==_hash(T.PLAN)
    assert r["signed_control_and_native_parity"]
    for z in r["roles"]:
        assert z["matched_total_clocks"]==z["onset_clocks"]+z["exact_non_onset"]
        assert z["changed_onset"]>0


def test_fitting_identical_examples_for_both_targets():
    r=_read(T.ROOT/"fitting-receipt.json")
    assert r["model_sha256"]==_hash(T.MODEL)
    assert r["protocol_sha256"]==_hash(T.PLAN)
    with np.load(T.MODEL) as z:
        assert len(z["key"])==len(z["reference"])==len(z["signed"])==r["clocks"]
        assert z["reference"].shape==z["signed"].shape==(r["clocks"],5)


def test_fresh_and_retention_rosters_disjoint():
    p=T.seal()
    d=p["decks"]["fresh"]
    ids={c["id"] for c in d["assessment"]}
    reserve=set(d["continuation_ids"])
    assert len(ids)==6 and ids.isdisjoint(reserve)
    assert ids.isdisjoint({r["id"] for r in p["retained"]})
    assert all(i%16==p["raw_residue"] for i in ids|reserve)
    assert len(set(d["signatures"].values()))==len(ids|reserve)
