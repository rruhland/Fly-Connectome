"""CL2022. Scope, causal revisions, movement bounds and independent accounting."""
import json

import numpy as np
import pytest

from scripts.continual import rival_patch as policy
from scripts.continual import rival_patch_trial as trial
from scripts.continual import rival_patch_score as score

LIMITS = np.array([[.086] * 5, [-2.] * 5, [2.] * 5])
QUERY = np.array([.04, 1.03, .39, -.14, -3.6, .04])


class Curved:
    def pose(self, q):
        return np.column_stack((q[:, :3], np.sin(q[:, 3:]), np.cos(q[:, 4])))


@pytest.fixture
def model():
    keys, codes = trial.base.bank()
    return policy.Memory.acquire(Curved(), keys, codes, np.zeros(5))


def test_scope():
    for branch in ("opening", "rejoin", "wait", "high_rejoin"):
        assert policy.eligible(branch, None)
        assert not policy.eligible(branch, 1)
    for branch in ("wide", "low", "high", "high_rear", "high_front", None):
        assert not policy.eligible(branch, None)


def test_terminal_residual_and_unchanged_readout(model):
    code, change, info = model.read(QUERY)
    assert info["mass"] >= 1. - 1e-10
    assert 0. < np.max(abs(change)) <= policy.RADIUS + 1e-12
    ids, w = policy.motor.address(model.keys, QUERY)
    np.testing.assert_array_equal(code, w @ model.codes[ids])
    ordinary = policy.motor.read((model.keys, model.codes, None), QUERY, model.home, LIMITS)
    stock, _ = model.decode(QUERY, model.home, LIMITS, "stock")
    np.testing.assert_array_equal(ordinary, stock)
    both, _ = model.decode(QUERY, model.home, LIMITS, "both")
    optics, _ = model.decode(QUERY, model.home, LIMITS, "patch")
    np.testing.assert_array_equal(both, optics)
    assert not np.array_equal(stock, optics)
    with pytest.raises(ValueError):
        model.decode(QUERY, model.home, LIMITS, "other")


def test_input_translation_cancels(model):
    class Moved(Curved):
        def pose(self, q):
            pose = super().pose(q)
            pose[:, :3] += [.2, -.3, .1]
            return pose
    moved = policy.Memory.acquire(Moved(), model.keys, model.codes, model.home)
    np.testing.assert_allclose(moved.read(QUERY)[1], model.read(QUERY)[1], atol=1e-11)


def test_four_read_revision_cannot_change_earlier_writes(monkeypatch, model):
    seen = []

    def packet(first, last):
        seen.append((first, last))
        return np.array([.01, .02, .01, -.05, .01, -.03]), .6

    monkeypatch.setattr(policy.revision, "change", packet)
    ref = np.array([.1, .3, .4, -.2, .2])
    for role in policy.ROLES:
        a = policy.Return(model, QUERY, ref, LIMITS, "rejoin", role, 1., 1)
        b = policy.Return(model, QUERY, ref, LIMITS, "rejoin", role, 1., 5)
        raw = np.stack([b.issue(k) for k in range(46)])
        changed = np.stack([a.issue(k) for k in range(46)])
        np.testing.assert_array_equal(raw[:4], changed[:4])
        assert not np.array_equal(raw[4:], changed[4:])
        assert np.max(abs(changed)) <= .8 and np.max(abs(raw)) <= .8
        assert a.after is not None and b.after is None
    assert seen == [(0, 4)] * len(policy.ROLES)


def test_independent_tallies():
    archived = json.loads((trial.ROOT / "summary.json").read_text())
    calculated = score.analyze()
    assert calculated.pop("cpu") > 0 and archived.pop("cpu") > 0
    assert calculated == archived
    assert calculated["pins"][str(trial.PLAN)] == trial.LOCK
    for panel in ("earlier", "next"):
        results = calculated[panel]
        for role in policy.ROLES:
            arm = results["counts"]["all"][role]
            assert len(arm["gains"]) - len(arm["displaced"]) == (
                arm["wins"][0] - results["counts"]["all"]["stock"]["wins"][0])
            assert len(arm["stable_gains"]) - len(arm["stable_displaced"]) == (
                arm["stable"] - results["counts"]["all"]["stock"]["stable"])
            measured = results["motion"][role]["measured"]
            assert measured["ticks"] == results["motion"]["stock"]["issued"]["ticks"]
    assert calculated["earlier"]["counts"]["1"]["stock"]["wins"][0] == 24
    assert calculated["next"]["counts"]["1"]["stock"]["wins"][0] == 23
