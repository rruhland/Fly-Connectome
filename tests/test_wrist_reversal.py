"""CL1828. Public clock, isolated timing changes, graded path and pin checks."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts.continual import wrist_reversal as motor, wrist_reversal_results as results

# This camera simulator imports historical experiment modules deeper than
# pytest assertion rewriting can traverse under the default recursion limit.
_limit = sys.getrecursionlimit()
try:
    sys.setrecursionlimit(max(_limit, 3000))
    from scripts.continual import wrist_reversal_screen as screen, wrist_reversal_room as room
    from scripts.continual import wrist_reversal_transfer as transfer
finally:
    sys.setrecursionlimit(_limit)


def frames(n):
    return [{"opening":dict(rise=1.1, ratio=.55), "choice":dict(originalH=8.)}]*n


def test_unchanged_timing_is_the_previous_feedback():
    from scripts.continual import context_reuse as old
    x = np.zeros((25, 35))
    side = np.linspace(-1., 1., len(x))
    o = np.array([1., -1., 3.])
    f = motor.features(frames(len(x)), o, [.4, .5, .6], side)
    w = screen.previous.load()
    expected = old.rates(x, old.design(8., 2., o, side), w[None])
    actual = motor.rates(x, f, w, np.zeros((1, *motor.SIZE)))
    np.testing.assert_allclose(expected, actual, atol=1.e-10, rtol=0.)


def test_monotone_causal_timing_under_extremes():
    rng = np.random.default_rng(12)
    weights = rng.normal(size=(20, *motor.SIZE))*1.e3
    x = np.zeros((36, 35))
    x[:, 0] = 7.
    side = rng.normal(size=len(x))
    def f(n):
        return motor.features(frames(n), np.ones(3), [.2, .9, .3], side[:n])
    full = f(len(x))
    assert np.max(np.diff(motor.shift(full, weights), axis=1)) < 0
    w = screen.previous.load()
    z = motor.rates(x, full, w, weights)
    for n in (0, 2, 15, 24):
        np.testing.assert_allclose(z[:, :n], motor.rates(x[:n], f(n), w, weights))
    np.testing.assert_array_equal(z[..., :2], np.broadcast_to(x[:, :2], z[..., :2].shape))
    with pytest.raises(ValueError):
        motor.shift(full, weights[..., :2])


def test_wrist_split_removes_no_other_coefficients():
    w = np.arange(np.prod(motor.SIZE)).reshape(motor.SIZE)
    d = motor.contrasts(w)
    np.testing.assert_array_equal(d["wrist"]+d["other"], w)
    assert not d["wrist"][:2].any()
    assert not d["other"][2].any()
    assert not d["generic"][:, :, 1:].any()


def test_release_and_whole_motion_have_different_prefixes():
    delta = np.zeros((10, 3))
    delta[:, 2] = [-7, -8, -8, -7, -4, 0, 3, 2, 0, 0]
    x = np.ones((len(delta), 35))
    copies, j = screen.tape_intervention(x, delta, [0, 0, 0])
    assert j == 6
    np.testing.assert_array_equal(copies["wait2"][:j, 24], delta[:j, 2])
    np.testing.assert_array_equal(copies["shift2"][2:, 24], delta[:-2, 2])
    for k in ("shift2", "wait2"):
        np.testing.assert_array_equal(copies[k][:, :2], x[:, :2])
        assert copies[k][:, 24].cumsum().min() == -34
    delta[:, 2] *= .5
    copy, j = screen.tape_intervention(x, delta, [0, 0, 0])
    assert j == len(delta)
    np.testing.assert_array_equal(copy["wait2"][:, 24], delta[:, 2])


def test_room_uses_disjoint_coefficient_fields():
    rng = np.random.default_rng(13)
    w = rng.normal(size=(4, *room.SIZE))
    x = np.zeros((17, 35))
    x[:, :2] = [4, .03]
    x[:, 2::11] = 4.
    x[:, 5::11] = .3
    b = room.basis(frames(len(x)))
    z = room.apply(x, b, w)
    np.testing.assert_array_equal(z[0, :, :2], x[:, :2])
    np.testing.assert_array_equal(z[2, :, 2::11], x[:, 2::11])
    np.testing.assert_array_equal(z[1, :, 5::11], x[:, 5::11])
    np.testing.assert_allclose(z[1, :, 6::11], b@w[1, :, :, 0])
    x[0, 8] = 1.
    with pytest.raises(ValueError):
        room.apply(x, b, w)


def test_verify_main_comparisons():
    data = screen.pair.read(screen.REPLAY)
    out = json.loads((results.ROOT/"results.json").read_bytes())
    assert len(data["rows"]) == 36
    fresh = results.summarize(data["rows"])
    assert json.loads(json.dumps(fresh, default=lambda x:x.tolist())) == {k:out[k] for k in fresh}
    assert len(fresh["timing"]["2"]["release"]["seeds"]) == 34
    assert not fresh["advance"]
    for p in (data, out, json.loads(screen.FIT.read_bytes())):
        for name, expected in p["pins"].items():
            assert not Path(name).is_absolute()
            assert sha256(Path(name).read_bytes()).hexdigest() == expected


def test_followup_is_held_out():
    _, training = transfer.load()
    d = screen.pair.read(transfer.RESULT)
    assert len(d["rows"]) == 12
    assert all(182001 <= r["seed"] <= 182024 and r["panel"] == "varied" for r in d["rows"])
    check = transfer.summarize(d["rows"], training)
    assert json.loads(json.dumps(check, default=lambda x:x.tolist())) == {k:d[k] for k in check}
    for name, expected in d["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == expected


def test_timing_after_matching_cumulative_travel():
    from scripts.continual import wrist_reversal_distance as distance
    d = json.loads((results.ROOT/"distance.json").read_bytes())
    rows = screen.pair.read(screen.REPLAY)["rows"]
    for step in (2, 4):
        check = distance.summary(rows, step)
        assert check == d["stats"][str(step)]
        assert len(check["equal"]) == check["stats"][f"shift{step}"]["speed"] == 33
        assert check["stats"][f"shift{step}"]["peak"] < 45
    for name, expected in d["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == expected


def test_responsive_comparison_and_holds():
    from scripts.continual import wrist_reversal_play_score as score
    d = screen.pair.read(score.RESULT)
    rows = d["rows"]
    assert [r["seed"] for r in rows] == [182801+i for i in score.experiment.INDICES]
    assert [r["level"] for r in rows] == [.61, .64, .67]*4+[None, None]
    for r in rows:
        assert all(not p["removed"] for p in r["proof"].values())
        if r["level"] is None:
            assert "motion" not in r
        else:
            for role in score.experiment.ROLES:
                assert r[role]["n"] == r["motion"][role]["phases"][6]
                assert r[role]["floor"] == min(r["motion"][role]["phases"])
    check = score.summary(rows)
    assert json.loads(json.dumps(check, default=lambda x:x.tolist())) == {k:d[k] for k in check}
    for name, expected in d["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == expected
