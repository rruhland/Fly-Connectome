from dataclasses import replace
import json

import numpy as np
import pytest

from scripts.continual import shoulder_support as s, shoulder_support_phase as phase


@pytest.fixture(scope="module")
def desk():
    rows, _ = s.data()
    base = np.array(json.loads(s.old.BASE.read_bytes())["gain"])[0]
    return rows, base


def test_signed_and_grouped_inputs(desk):
    rows, base = desk
    tape = s.batch(rows[10:], rows[:10], base, "nominal", "signed", False)
    actual = s.old.archive()[0]["predictions"]["signed"]
    for r, y in zip(tape["records"], actual, strict=True):
        np.testing.assert_allclose(r["p"], y[:, 0], atol=1.e-10)
    grouped = s.batch(rows, rows, base, "dated", "pulse", True)
    assert len(grouped["fits"]) == 7
    for opening, model in grouped["fits"].items():
        assert model["keys"] == [r.key for r in rows if r.u[0, 0] != opening]


@pytest.mark.parametrize("clock", s.CLOCKS)
def test_causal_and_positive_direct_response(desk, clock):
    rows, base = desk
    row = rows[-1]
    shuffled = replace(row, q=row.q[::-1], u=row.u.copy())
    shuffled.u[3:] *= -3
    for mode in s.MODES:
        w = s.fit(rows[:10], base, clock, mode)
        def predict(t):
            return s.predict(t, base, clock, mode, w)
        np.testing.assert_allclose(predict(shuffled)[:3], predict(row)[:3])
        if mode in ("nonnegative", "other", "pulse"):
            trial = s.isolated(row, None)
            baseline = predict(trial)
            trial.u[0, 0] = -9.
            assert (predict(trial) <= baseline+1.e-10).all()


def test_phase_matches_brute_force():
    e = (np.arange(10000)+.5)*.0001-.5
    for p in ([0., -.12, .34, .48], [0., .21, .23, .99], [0., .44, 1.17, 1.62]):
        q = [0., 0., 1., 1.]
        readings = np.floor(e[:, None]+p+.5)
        assert phase.signs(q, p) == pytest.approx((readings[:, 2]-readings[:, 1] == 1.).mean())
        assert phase.interval(q, p)["width"] == pytest.approx(np.all(readings == q, axis=1).mean())


def test_pair_timing(desk):
    rows, base = desk
    assert len(s.pairs(rows, 3)) == 6
    lag = phase.contrast(rows, (45, 47), "dated", 1, base)
    assert lag["observed"] == 2.
    assert lag["on_first"] == lag["on_second"] == 0.
    assert max(lag["age_after_ack"]) < 25.
    fast = phase.contrast(rows, (45, 47), "earlier", 1, base)
    assert 0. < fast["on_first"] < .016
