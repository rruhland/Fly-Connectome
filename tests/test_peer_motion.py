"""Tests of the CL1657 phase comparison and signed response certificates."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual.peer_motion import STEP, Evidence, Observer, counts, phase
from scripts.continual.peer_motion_bound import certificate, paths
from scripts.continual.peer_motion_score import ROOT, average_precision, digest, score


def test_phase_from_other_axes_only():
    assert phase(0, -1, [-7, -2, 3], [0]*3) == 0
    assert phase(1, 1, [-2, 3, 1], [0]*3) == 1
    assert phase(2, -3, [1, -1, -7], [-2, 1, 0]) == 2
    assert phase(0, 3, [2, -1, 1], [5, 0, 0]) == 3
    np.testing.assert_array_equal(counts([-.18, .35, .09]), [-2, 4, 1])
    with pytest.raises(ValueError):
        counts([np.nan]*3)


def test_smoothed_likelihood_ratio():
    bank = Evidence()
    assert bank.reweight(.5, 1) == .5
    bank.learn(1, True)
    # P(bin | turn) = 2/5, P(bin | no turn) = 1/4
    assert bank.reweight(.5, 1) == pytest.approx(8/13)
    assert bank.reweight(0., 1) == 0.
    assert bank.reweight(1., 1) == 1.


def test_completed_labels_and_phase_controls():
    observer = Observer()
    u = np.zeros(3)
    for q in ([0, 0, 0], [-3, -2, 0], [-6, -2, 0]):
        observer.tick(u, np.array(q)*STEP, practice=True)
    assert observer.pending[0]["index"] == {"carry": 2, "command": 3, "delay": 0}
    risk = dict(observer.pending[0]["risk"])
    complete = observer.tick(u, np.array([-4, -2, 0])*STEP, practice=True)
    assert len(complete) == 1 and complete[0]["event"] and complete[0]["risk"] == risk
    observer.begin()
    assert not observer.pending
    assert observer.models["carry"].hist[1, 2] == observer.models["frozen"].hist[1, 2] == 2
    assert observer.models["reset"].hist.sum() == observer.models["cold"].hist.sum() == 8
    for q in ([0, 0, 0], [-2, 0, 0], [0, 0, 0]):
        observer.tick(u, np.array(q)*STEP, practice=False)
    assert observer.models["cold"].hist[1, 3] == 2
    assert observer.models["frozen"].hist[1, 3] == 1
    assert observer.models["carry"].hist.sum() == 12


def test_ap_ties_and_lost_true_calls():
    events = np.array([True, False, True])
    assert average_precision(events, np.array([1., 1., 1.])) == pytest.approx(2/3)
    assert average_precision(~events, np.array([1., 1., .1])) == .5
    rows = [{"event": e, "risk": dict.fromkeys(
        ["carry", "delay", "command", "reset", "frozen", "cold"], .4) | {"base": .5}} for e in events]
    result = score(rows)["models"]
    assert result["base"]["tp"] == result["carry"]["lost"] == 2


def test_fixed_lag_with_nonuniform_read_clock():
    u = np.array([-5, -7, -3, -1, 0])
    t = np.array([0, 32, 67, 100, 135])
    a = t + np.array([8, 7, 8, 6, 8])
    p = paths(u, t, a, 2, 2)
    # Independent enumeration on a half millisecond grid. All cuts are integral.
    expected = set()
    for lag in np.arange(0, 150, .5):
        x = [sum(np.diff(u, prepend=0)[a <= s-lag]) for s in t[::2]]
        expected.add((x[0]-x[1], x[2]-x[1]))
    assert set(map(tuple, p["fixed"])) == expected
    assert expected <= set(map(tuple, p["ordered"]))
    with pytest.raises(ValueError):
        paths(u, t, t-1, 2, 2)


def test_certificate_cannot_exclude_its_own_mixture():
    rng = np.random.default_rng(1657)
    for _ in range(40):
        motions = rng.integers(-20, 20, size=(20, 2))
        motions[0] = 0
        w = rng.uniform(-.5, 1., len(motions))
        w /= max(1., w.sum())
        legs = w @ motions + rng.uniform(-1., 1., 2)
        assert certificate(legs, motions)["mass"] <= -np.minimum(w, 0).sum() + 1e-10
    assert certificate([3, 3], np.zeros((1, 2)))["mass"] is None


def test_signed_lag_bound_from_desk_requests():
    # Relative shoulder commands on 51, through the last write before read 10.
    commands = np.array([-7, -11, -14, -18, -19, -19, -18, -18, -18, -18, -18])
    t = np.arange(len(commands))*33
    ordered = paths(commands, t, t+8, 8, 2)["ordered"]
    assert certificate([11, 3], ordered)["mass"] == pytest.approx(1/20)
    assert certificate([11, 3], ordered, gain=1.25)["mass"] == pytest.approx(.75/20)
    assert certificate([11, 3], ordered, error=2.)["mass"] == 0


def test_archived_rows_and_certificates():
    data = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    bound = json.loads(gzip.decompress((ROOT/"bounds.json.gz").read_bytes()))
    assert digest(ROOT/"results.json.gz") == bound["pins"][str(ROOT/"results.json.gz")]
    for source in ("desk", "sim"):
        assert score(data[source]["rows"]) == data[source]["scores"]["all"]
    assert len(data["desk"]["rows"]) == 181
    for row in bound["r8"]["rows"] + bound["r7"]["rows"]:
        for key in ("unit", "high", "noisy", "both"):
            fixed, ordered = [row["result"][m][key] for m in ("fixed", "ordered")]
            assert ordered["mass"] <= fixed["mass"] + 1.e-12
