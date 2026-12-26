import numpy as np
from scripts.continual.recovery_scale import STEP, compare, native, target


def tape(ref, pos):
    return [(i*100/3, np.full(3, x*STEP), np.full(3, y*STEP))
            for i, (x, y) in enumerate(zip(ref, pos, strict=True))]


def test_request_observed_before_response():
    d = target(tape([3, 6, 2, 9], [0, 1, 3, 6]))
    assert len(d["reversal"]) == 1
    x = d["active"][0]
    np.testing.assert_equal(x[:18:3], [3, 3, -4, 1, 2, 3])
    assert np.isnan(x[-1])


def test_short_no_padding():
    q = np.zeros((8, 3))
    assert native(q, q, 0, 5).shape == (0, 30)
    assert native(q, q, 0, 7).shape == (0, 30)


def test_native_midpoint_and_prior():
    u = np.repeat([0, 0, 0, 3, 3, 6, 6, 2, 2], 3).reshape(-1, 3).astype(float)
    d = target(tape([0, 3, 6, 2, 2], [0, 0, 3, 6, 2]))
    q = u.copy()
    assert compare(d, native(q, u, 2, 8))["reversal"]["prior"] == 1
    u[3] = 0
    a = compare(d, native(q, u, 2, 8))["reversal"]
    assert a["both"] == 1 and a["half"] == 0


def test_hold_excludes_intervening_write():
    q = np.repeat(np.arange(7.)*2, 3).reshape(-1, 3)
    u = np.zeros_like(q)
    assert len(native(q, u, 0, 6)) == 1
    u[1] = .1
    assert len(native(q, u, 0, 6)) == 0


def test_one_witness_required():
    d = target(tape([3, 6, 2, 9], [0, 1, 3, 6]))
    r = np.tile(d["active"], (2, 1))
    r[0, 9] += 3
    r[1, 0] += 3
    a = compare(d, r)["active"]
    assert a["request"] == 1 and a["both"] == 0


def test_intervals_and_last_proposal():
    d = tape([1, 2, 3, 4, 0], [0, 0, 0, 1, 2])
    assert len(target(d)["active"]) == 2
    assert not len(target(d)["reversal"])  # last proposal has no new reading
    d[0] = (-50, *d[0][1:])
    v = target(d)["active"]
    assert len(v) == 1 and np.isnan(v[0, -1])


def test_nearest_exactly_matches_dense_scan():
    gen = np.random.default_rng(1480)
    w = gen.integers(-5, 6, (20, 30)).astype(float)
    r = gen.integers(-5, 6, (32, 30)).astype(float)
    r[:10] = w[:10] + gen.integers(-2, 3, (10, 30))
    r[0, 27:] = np.nan
    w[1, 27:] = np.nan
    result = compare({"active": w}, r)["active"]
    for n, field in [(9, "request"), (18, "both"), (27, "half"), (30, "prior")]:
        good = (abs(w[:, None, :n] - r[:, :n]) <= 2).all(2).any(1)
        assert result[field] == int(good.sum())
