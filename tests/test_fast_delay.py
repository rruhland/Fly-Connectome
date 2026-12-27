"""CL1878. Independent timing update, mechanical grading and fork checks."""
import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.continual import fast_delay as motor, fast_delay_pairs as pairs


def test_delay_update_is_joint_specific_and_predicts_before_observing():
    o = motor.Transient()
    with pytest.raises(RuntimeError):
        o.observe([1., 0., 0.])
    command_prediction = np.array([2., 1., 2.])
    output = o.predict(command_prediction)
    np.testing.assert_array_equal(output, command_prediction)
    output[:] = 12.
    command_prediction[:] = 20.
    with pytest.raises(RuntimeError):
        o.predict([0.]*3)
    o.observe([0., 1., 3.])
    k = .49*(-2)/(.75**2+.49*4.)
    np.testing.assert_allclose(o.delay, [-2*k, 0., k])
    predicted = o.predict([-2., 1., 0.])
    np.testing.assert_allclose(predicted, [-2., 1., 0.]+o.delay*[4., 0., 2.]+o.residual)


def test_unexcited_joint_uses_signed_residual_then_resets():
    o = motor.Transient()
    o.predict([0.]*3)
    o.observe([12., 0., -6.])
    np.testing.assert_array_equal(o.delay, [0.]*3)
    np.testing.assert_array_equal(o.predict([0.]*3), [1.5, 0., -1.5])
    np.testing.assert_array_equal(motor.Transient().predict([0.]*3), [0.]*3)


@pytest.mark.parametrize("v", [[1., 2.], [1., 2., np.nan], [1., np.inf, 3.]])
def test_invalid_pitch_observation_refused(v):
    with pytest.raises(ValueError):
        motor.Transient().predict(v)


def test_predictor_is_causal_across_joint_and_timing_updates():
    memory = np.r_[np.tile([.5, .25, .25, 0., 0., 0., 0., 0.], 3), np.eye(24).ravel()]
    original = memory.copy()
    writes = np.arange(21).reshape(-1, 3)%5
    q = np.zeros((8, 3))
    a, b, c = motor.replay(memory, writes, q)
    q[3:] += 2
    x, y, z = motor.replay(memory, writes, q)
    np.testing.assert_array_equal(a[:3], x[:3])
    np.testing.assert_array_equal(b[:3], y[:3])
    np.testing.assert_array_equal(c[:2], z[:2])
    assert np.any(b[3] != y[3]) and np.any(c[2] != z[2])
    np.testing.assert_array_equal(memory, original)


def test_matched_control_does_not_freeze_before_current_revision():
    m = ("fast", "lock")
    x = np.zeros((4, 35))
    x[:, :2] = (4., .05)
    w = np.tile(np.arange(12), (2, 1))
    p = motor.policy(x, np.eye(4), w, m, revision=1)
    np.testing.assert_array_equal(p[1, :, 9], [7, 7, 8, 8])
    np.testing.assert_array_equal(p[1, :, :2], x[:, :2])
    np.testing.assert_array_equal(p[:, :, 10:13], w.reshape(2, 4, 3))
    assert not x[:, 2:].any()
    x[0, 9] = 1.
    with pytest.raises(ValueError):
        motor.policy(x, np.eye(4), w, m)


def test_first_receipt_not_required_for_a_blank_offer():
    empty = motor.policy(np.zeros((0, 35)), np.zeros((0, 4)), np.zeros((1, 12)), ["fast"])
    assert empty.shape == (1, 0, 35)


def test_rank_half_ties():
    assert pairs.rank([1., 1.], [1., 1.]) == .5
    assert pairs.rank([1., 1.], [1., 0.]) == .75


@pytest.fixture(scope="module")
def archive():
    raw = pairs.SOURCE.read_bytes()
    witness = json.loads((pairs.ROOT/"pairs.json").read_bytes())
    assert sha256(raw).hexdigest() == witness["pins"][str(pairs.SOURCE)]
    return json.loads(gzip.decompress(raw))["panels"]


def test_matched_fork_and_early_exit_remain_unchanged(archive):
    for panel in archive.values():
        assert len(panel) == 48
        for r in panel:
            start, rev = r["start"], r["revision"]
            cut = None if rev is None else start+rev+1
            assert r["fast"]["pitch"][:cut] == r["lock"]["pitch"][:cut]
            if start is None:
                assert r["forecast"] is None
            for k in motor.ROLES:
                lo = None if start is None else start+1
                assert r[k]["pitch"][:lo] == r["landing"]["pitch"][:lo]
                assert r[k]["n"] == r[k]["phases"][6]
                assert min(r[k]["phases"]) == r[k]["floor"]


def test_no_lost_primary_power_obscured_by_totals(archive):
    rows = archive["delay"]
    assert sum(r["landing"]["n"] for r in rows) == 71
    assert all(r["landing"]["n"] == r["fast"]["n"] for r in rows)
    assert sum(r["fast"]["first"] is not None for r in rows) == 41
    x = pairs.contrast(rows)
    assert x["n"] == 37 and x["increase_decrease"] == 26
    assert len(x["floor"]) == 1 and x["floor"][0]["seed"] == 182022


def test_replay_from_saved_ordinary_commands(archive):
    for row in archive["ordinary"]:
        if row["start"] is None:
            continue
        left, right = row["start"], min(len(row["landing"]["pitch"])-1, row["stop"])
        u = np.diff(row["landing"]["pitch"][left-1:right], axis=0)
        q = np.floor(np.array(row["landing"]["measured"][left:right+1])/motor.STEP+.5)
        slow, fast, _ = motor.replay(row["state"], u, q)
        np.testing.assert_allclose(slow, row["forecast"]["slow"])
        np.testing.assert_allclose(fast, row["forecast"]["fast"])


def test_six_public_shoulder_events_remain_in_the_report():
    d = json.loads((pairs.ROOT/"desk.json").read_bytes())
    events = d["reversals"]
    assert [v["id"] for v in events] == [51, 52, 53, 56, 56, 57]
    assert sum(v["held"] for v in events) == 3
    assert all(v["observed"] >= 2 for v in events)
    assert len(d["rows"]) == 18
