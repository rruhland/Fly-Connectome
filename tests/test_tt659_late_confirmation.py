from scripts.experimental import tt659_late_confirmation as T
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_confirmation_disjoint_from_selection_and_body_lessons():
    cases = _read(T.PLAN)["cases"]
    old = {r["parent"] for r in _read(T.T.ROOT/"summary.json")["rows"]}
    use = _read(T.T.T.PLAN)["use"]
    ids = _read(T.T.B.INDEX)["rows"]
    training = {ids[i][k] for i in use for k in ("parent","id")}
    assert len({c["parent_id"] for c in cases})==24
    assert all(c["parent_id"] not in old|training for c in cases)


def test_changed_native_openings_have_replay_and_clearance():
    f = T.ROOT/"summary.json"
    s = _read(f)
    proof = _read(T.ROOT/"signed.json")
    assert proof["summary"]==_hash(f) and s["protocol"]==_hash(T.PLAN)
    rows = {v["id"]:v for v in s["rows"] if v["stock"]["legal"]!=v["late"]["legal"]}
    assert {v["id"] for v in proof["proofs"]}==set(rows)
    for v in proof["proofs"]:
        r = rows[v["id"]]
        assert v["source"]==r["sha256"]==_hash(T.ROOT/f'{v["id"]}-late.json.gz')
        assert v["grade"]==r["late"]
        assert v["clearance"]["samples"] and not v["clearance"]["penetration_samples"]
