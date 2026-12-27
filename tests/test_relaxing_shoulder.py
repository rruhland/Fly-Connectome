"""Independent scalar reference and event checks for the CL1661 arm stress."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual.relaxing_shoulder import simulate, objective
from scripts.continual.relaxing_shoulder_score import ROOT, assess, digest, summarize
from scripts.continual.relaxing_shoulder_stress import events, radius

P = np.array([1.5, .7, .35, 1.1, .47, .35, .12])


def reference(u, p, observed=None):
    lag, damping, gain, factor, spring, rate, drag = p
    anchor = 0.
    trace = [0.]
    for i in range(len(u)-1):
        target = np.interp(i-lag, np.arange(-1, len(u)), np.r_[0, u], left=0.)
        q = trace if observed is None else observed
        speed = q[i]-q[i-1] if i else 0.
        momentum = speed*damping + gain*(target*factor-q[i]) + spring*(anchor-q[i])
        trace.append(q[i]+np.sign(momentum)*max(abs(momentum)-drag, 0))
        anchor = rate*q[i]+(1-rate)*anchor
    return trace


@pytest.mark.parametrize("reset", (False, True))
def test_scalar_reference_and_prefix(reset):
    rng = np.random.default_rng(3)
    u = rng.integers(-15, 15, size=(27, 3))
    q = rng.integers(-15, 15, size=u.shape) if reset else None
    if reset:
        q[0] = 0
    p = np.tile(P, (4, 1))
    p[:, 0] = [0., 1.5, 3.31, 4.]
    output = simulate(u, p, measured=q)
    for j, param in enumerate(p):
        for col in range(u.shape[1]):
            predicted = reference(u[:, col], param, q[:, col] if reset else None)
            np.testing.assert_allclose(output[:, j, col], predicted, atol=1e-11)
    u[12:] *= -1
    if reset:
        q[12:] *= -1
    np.testing.assert_array_equal(output[:13], simulate(u, p, measured=q)[:13])


def test_mask_excludes_unobserved_padding():
    prediction = np.array([[0., 0.], [1., 3.], [2., 42.]])[:, None, :]
    t = np.array([[0., 0.], [1., 2.], [3., 0.]])
    mask = np.array([[True]*2, [True]*2, [True, False]])
    assert objective(prediction, t, mask)[0] == pytest.approx(10/3)


def test_stability_for_simple_spring():
    p = P.copy()
    p[[0, 1, 4, 6]] = 0
    p[2], p[5] = .4, .7
    assert radius(p[None])[0] == pytest.approx(.6)
    with pytest.raises(ValueError):
        radius(P[None])
    with pytest.raises(ValueError):
        simulate(np.ones((2, 1)), P)


def test_direction_and_timing():
    u = np.zeros((7, 3))
    q = np.array([0, -4, -2, 0, 2, 1, 0])
    y = np.array([0, -2, -4, -1, -1, 2, 0])
    result = summarize([assess("demo", u, q, y)])
    assert result["hits"] == 0 and result["near"] == 1
    assert result["held_extras"] == result["extras"] == 2
    assert summarize([assess("demo", u, q, q)])["held_hits"] == 1


def test_stress_bank_counts_against_scalar_scorer():
    rng = np.random.default_rng(1661)
    trials = []
    for n in (8, 14, 26):
        u = rng.integers(-18, 18, size=(n, 3))
        q = rng.integers(-5, 5, size=n)
        q[0] = 0
        trials.append((str(n), u, q))
    p = np.tile(P, (5, 1))
    p[:, 0] = np.arange(5)
    _, hits, extra = events(trials, p)
    for j, params in enumerate(p):
        rows = [assess(key, u, q, reference(u[:, 0], params)) for key, u, q in trials]
        summary = summarize(rows)
        assert summary["hits"] == hits[j].sum()
        assert summary["extras"] == extra[j]


def test_saved_replay_and_hindsight_separation():
    saved = ROOT/"results.json.gz"
    data = json.loads(gzip.decompress(saved.read_bytes()))
    stress = json.loads(gzip.decompress((ROOT/"stress.json.gz").read_bytes()))
    assert stress["pins"][str(saved)] == digest(saved)
    assert stress["sizes"]["any"] + stress["rejected"] == 2**17 + 1
    for name, (params, _) in data["fits"].items():
        j = list(data["fits"]).index(name)+1
        for key, trajectory in data["forecasts"].items():
            x = np.asarray(trajectory["u"])[:, 0]
            np.testing.assert_allclose(reference(x, params), np.array(trajectory["roll"])[:, j], atol=1e-10)
    assert np.isclose(stress["selected"]["minimum"]["loss"], data["fits"]["no_friction"][1])
    assert stress["audit"]["both"]["counts"]["close"] == 0
