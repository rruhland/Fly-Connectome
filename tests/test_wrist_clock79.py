"""CL2079. Pure simulation with archived public observations only."""
import json

import numpy as np
import pytest

from scripts.continual.wrist_clock79 import ROOT, SCALE, Clock, bodies, replay
from scripts.continual.wrist_clock79_fit import recordings
from scripts.continual.wrist_clock79_score import challenge, masks, validate


def direct(body, targets):
    """Independent one-ms integration using the whole past sequence, no ring."""
    params = body[:24].reshape(3, 8)
    delay, rate, zeta, slack, bias, gain, limit, reaction = params.T
    result = []
    q, v = np.zeros(3), np.zeros(3)
    for i in range(len(targets)):
        u = np.array([np.interp(i - d, np.arange(-1, i+1),
                                np.r_[0., targets[:i+1, j]])
                      for j, d in enumerate(delay)])
        pull = gain * u - q + bias * slack
        e = np.sign(pull) * np.maximum(0., np.abs(pull) - slack)
        raw = rate**2 * e - 2. * rate * zeta * v
        raw -= reaction * np.clip(raw[1], -limit[1], limit[1])
        velocity = np.clip(v + .001 * np.clip(raw, -limit, limit), -100/SCALE, 100/SCALE)
        q = q + .0005 * (velocity + v)
        result.append(q)
        v = velocity
    return np.asarray(result)


def test_independent_grid_and_split_reissue():
    model = bodies()["coupled"]
    t = recordings([56])[0]
    # Sample the retained target at each left grid boundary from logged receipts.
    issued = np.rint((t.ms[:-1] + t.rows[:, 1] * 1000) * 1000) / 1000
    grid = np.arange(int(np.ceil(t.ms[-1])))
    ids = np.searchsorted(issued, grid, side="right")
    u = np.vstack([np.zeros(3), t.u])[ids]
    positions = np.vstack([np.zeros(3), direct(model, u)])
    # Interpolating the bracketing samples should miss constant acceleration
    # by at most a*h^2/8, plus floating point roundoff.
    predicted = replay(model, t.rows)
    index = np.floor(t.ms[1:]).astype(int)
    remainder = (t.ms[1:] - index)[:, None]
    interpolated = positions[index] * (1. - remainder) + positions[index + 1] * remainder
    assert np.all(abs(interpolated-predicted) <= model[6:24:8] * 1.e-6 / 8 + 1.e-10)


@pytest.mark.parametrize("key", ["coupled", "coalesce", "positive_wait", "lag"])
def test_elapsed_consistency(key):
    a, b = Clock(bodies()[key]), Clock(bodies()[key])
    for u in ([5., 20., 4.], [10., -18., -26.], [0., 0., 0.]):
        q = a.step(u, .133333)
        for dt in (.0055, .00025, .093, .034583):
            r = b.step(u, dt)
        np.testing.assert_allclose(q, r, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(a.velocity, b.velocity, atol=1.e-9, rtol=0)
        np.testing.assert_array_equal(a.step([10.] * 3, 0.), q)


def test_sign_bounded_and_hold():
    law = bodies()["coupled"]
    for sign in (-1., 1.):
        clock = Clock(law)
        assert not clock.step([0.] * 3, .5).any()
        u = [20. * sign] * 3
        velocity = [clock.velocity]
        for _ in range(160):
            clock.step(u)
            velocity.append(clock.velocity)
        assert np.max(np.abs(velocity)) * SCALE <= 100.00001
        assert np.all(abs(np.diff(velocity, axis=0)) <= law[6:24:8] * .010 + 1.e-9)
        q = clock.step(u, .5)
        assert np.all(q * sign > 5)
        assert np.all(q * sign < 40)  # repeated requests don't accumulate
        assert np.max(abs(clock.velocity)) < .01


def test_guards_and_copy_boundary():
    body = bodies()["coupled"]
    clock = Clock(body)
    body[:] = np.nan
    q = clock.step([1., 0., -20.], .100)
    q[:] = np.nan
    assert np.isfinite(clock.step([0., 0., 0.])).all()
    bad = Clock(body)
    with pytest.raises(ValueError):
        bad.step([1., 2., 3.])
    for u, dt in [([1., 2.], .1), ([0., 0., np.nan], .01), ([0.] * 3, -.01),
                  ([513., 0., 0.], .1), ([0.] * 3, np.inf)]:
        with pytest.raises(ValueError):
            clock.step(u, dt)
    with pytest.raises(ValueError):
        replay(bodies()["coupled"], [[1, -.1, .1, 0., 0., 0.]])


def test_public_holds_reversals_and_training_split():
    data = json.loads((ROOT / "bodies.json").read_bytes())
    assert data["ids"] == list(range(41, 51))
    later = recordings(range(51, 59))
    assert sum(masks(t)["held"].sum() for t in later) == 72
    score = validate(bodies())
    assert score["completed"] == 413
    assert len(score["events"][2]["observed"]) == 6
    assert not score["events"][3]["observed"]
    assert score["timing"]["longer_than_period"][100] == 205
    assert not score["gate"]["passed"]
    assert score["summary"]["signed"]["position"]["mae"] == pytest.approx(2.052, abs=.0005)
    assert not score["events"][2]["coupled"]["hits"]


def test_unsupported_regimes_and_reversal_memory():
    p = challenge(bodies())
    s = p["coupled"]["steps"]
    assert s["reversing"]["adverse_counts"] > 4.
    assert s["settled"]["adverse_counts"] < .01
    assert s["reversing"]["half_ms"] > s["settled"]["half_ms"]
    assert p["positive_wait"]["steps"]["positive"]["half_ms"] == s["positive"]["half_ms"] + 25
    assert p["positive_wait"]["steps"]["negative"] == s["negative"]
    for hz in (30, 40):
        assert p["coalesce"]["periodic"][hz] == p["coupled"]["periodic"][hz]
    assert p["coalesce"]["periodic"][100]["largest_delta_from_coupled"] > 3.
