"""CL2034 memory timing, trajectory bounds and independent saved report checks."""
import json

import numpy as np
import pytest

from scripts.continual import rival_reversal as arm
from scripts.continual import rival_reversal_encoder as encoder
from scripts.continual import rival_reversal_live as live
from scripts.continual import rival_reversal_lock as lock
from scripts.continual import rival_reversal_reissue as reissue
from scripts.continual import rival_reversal_score as score

ROOT = encoder.ROOT
F = [.2, .98, .4, 0., -3., .2]
PACKET = [0., -.8, .9, 0., -3., .1]


def stream(n):
    for i in range(n):
        q = np.array([0., 0., -.2 - i * .04, 0., 0.])
        ref = np.array([0., 0., -1.65, 0., 0.])
        yield [False, PACKET, q, ref]


def test_signed_target_and_missing_observations():
    q = np.zeros((7, 5))
    q[:, 2] = [1., .9, .8, 1., 1., 1., .7]
    assert arm.excursion(q) == pytest.approx(.5)
    with pytest.raises(ValueError):
        arm.excursion(q[:6])
    assert arm.target(list(stream(6)), 0) is None
    assert arm.observe(list(stream(5)), 5) is None


def test_training_and_activation_use_opposite_sides_of_window():
    start = arm.tick(F)
    track = list(stream(start + arm.HORIZON + 1))
    a, b = (arm.Histories(arm.Memory()) for _ in range(2))
    x = a.sample(0, F, track, 0)
    for obs in track[start+1:]:
        obs[2][2] = 0.
    y = b.sample(0, F, track, 0)
    assert x["prediction"] == y["prediction"] and x["strength"] == y["strength"]
    assert x["target"] != y["target"]
    assert not np.array_equal(a.carry.rhs, b.carry.rhs)
    a.sample(1, F, track, 0)
    assert (a.carry.n, a.reset.n, a.frozen.n) == (2, 1, 0)


def test_interrupt_and_delayed_write():
    prior = arm.Memory()
    controller = live.Reversal(prior, [0., 0., .66, 0., 0.])
    count = arm.tick(F) + arm.HORIZON
    for length in (count, count + 1):
        controller.cue(F)
        for i, (_, packet, q, ref) in enumerate(stream(length)):
            assert controller.memory.n == 0
            controller.step(packet, q, ref, np.zeros(5))
        controller.stop()
        assert controller.memory.n == int(length > count)
    assert prior.n == 0


def test_gate_and_clipping():
    start = arm.tick(F)
    assert start == 15
    key = arm.inputs([0,0,-.5], [0,0,-1.5], [0,0,-.3], [0,0,-1.5])
    assert arm.demand(F, None, key) == 0.
    assert arm.demand(F, [0., -.9, 1., 0., 3., 0.], key) == 0.
    assert arm.demand(F, PACKET, key) == 1.
    original = np.array([.8, -.8, .7, 0., 0.])
    rates = np.array([arm.command(original, k, start, np.ones(5), 1.) for k in range(46)])
    assert np.max(abs(rates)) <= .8
    assert (rates[:start] == original).all() and (rates[-1] == original).all()
    assert sum(arm.SHAPE) == pytest.approx(0., abs=1.e-12)


def test_prior_and_prospective_lock():
    files = set()
    stored = encoder.prior(files)
    fit = arm.fit(encoder.games(encoder.TRAIN, "joint", files))
    assert fit.n == stored.n
    np.testing.assert_array_equal(fit.gram, stored.gram)
    np.testing.assert_array_equal(fit.rhs, stored.rhs)
    lock.check(files)
    assert not any("cl2028_rival_fresh" in str(p) for p in files)


@pytest.mark.parametrize("panel", ["earlier", "next", "carry"])
def test_public_reissue_and_paired_counts(panel):
    saved = score.checked(ROOT / f"reissue-{panel}.json", set())
    assert reissue.reissue(panel, set()) == {k:saved[k] for k in ("rows", "matched_commands", "history")}
    data = score.checked(ROOT / f"{panel}.json.gz", set())
    summary = json.loads(score.REPORT.read_bytes())
    assert score.report(data) == summary["panels"][panel]
    for r in data["rows"]:
        assert all(g["reason"] is None or not g["reason"] for g in r["guards"].values())


def test_summary_recalculation():
    saved = score.checked(score.REPORT, set())
    replica = score.summary(["earlier", "next", "carry"])
    for r in (saved, replica):
        del r["cpu"]
    assert saved == replica
