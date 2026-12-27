import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import travel_rate as motor

ROOT = Path("artifacts/cl1855_travel_rate")


def read(name):
    with gzip.open(ROOT/f"{name}.json.gz") as handle:
        return json.load(handle)


def context():
    frame = dict(opening=dict(rise=1.1, ratio=.55), choice=dict(originalH=8.))
    return [frame, None], np.array([5., -5., 0.]), np.eye(3, 8).flatten()


def test_context_uses_only_public_opening():
    frames, origin, initial = context()
    lead, speed, lag, room = motor.describe(frames, origin, initial)
    assert lead == pytest.approx(8.-66/9.81)
    assert speed == 2.
    np.testing.assert_array_equal(lag, [1., 2., 3.])
    np.testing.assert_array_equal(room, [34., 29., 34.])
    assert motor.describe([], origin, initial) is None


def test_controller_is_causal_and_preserves_bounds_columns():
    x = np.random.default_rng(0).normal(size=(40, 35))
    w = np.array(read("fit")["w"])[None]
    c = motor.describe(*context())
    a = motor.rates(x, c, w)
    np.testing.assert_array_equal(a[0, :, :2], x[:, :2])
    np.testing.assert_array_equal(motor.rates(x, c, w*0)[0], x)
    for n in (1, 4, 16, 32):
        np.testing.assert_array_equal(motor.rates(x[:n], c, w)[0], a[0, :n])
    assert motor.rates(x[:0], None, w).shape==(1, 0, 35)


def test_travel_gain_reconstructs_analytic_rate():
    x = np.ones((20, 35))
    c = motor.describe(*context())
    w = np.array([[1., 12., 1., *([0.]*9)]])
    u = np.array([-25., 0., 10.])
    v = np.array([-7., 3., -2.])
    for erased in (False, True):
        row = motor.rates(x, c, w, erased)[0, -1, 2:].reshape(3, 11)
        actual = row[:, 0]+row[:, 2]*u/24+row[:, 3]*v/8+.32*v-.10*u
        np.testing.assert_allclose(actual, 0. if erased else -(u+c[-1])/2.5, atol=1.e-10)


def test_scores_recomputed_and_no_future_lesson():
    data = read("results")
    rows = []
    for name, panel in data["panels"].items():
        for i, r in enumerate(panel["rows"]):
            slot = i%(6 if name=="original" else 4)
            assert r["source"] is None or 0<=r["source"]<slot
            if slot==0:
                assert r["choice"][1]==0
            rows.append(r)
    assert len(rows)==72
    for j, (role, v) in enumerate(data["total"].items()):
        counts = np.array([np.array(r["counts"])[:, r["choice"][j]] for r in rows])
        assert counts.shape==(72, 13)
        assert v["n"]==counts[:, 6].sum()
        assert v["floor"]==counts.min(1).sum()
        assert v["turn"]==sum(r["turn"][r["choice"][j]] for r in rows)
    assert data["total"]["carry"]["n"]==109
    assert data["total"]["ordinary"]["n"]==111
    assert data["total"]["carry"]["lost"]==0
    assert data["total"]["best"]["n"]==113
