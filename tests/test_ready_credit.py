"""Independent checks of the Ready posterior, common commands and archived outcomes."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

import numpy as np
import pytest

from scripts.continual import ready_credit as study, ready_credit_parts as parts


@pytest.fixture(scope="module")
def data():
    def read(name):
        z = json.loads(gzip.decompress((study.ROOT/name).read_bytes()))
        assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k, v in z["pins"].items())
        return z
    return read("results.json.gz"), read("parts.json.gz")


def test_empty_and_missing_axis():
    rng = np.random.default_rng(1745)
    u = np.zeros((60, 3))
    w = np.r_[rng.normal(size=24), np.eye(24).ravel()]
    x, y = study.design(u, u)
    assert not len(x) and not len(y)
    np.testing.assert_array_equal(study.condition(w, x, y), w)
    u[10:, 1] += 1
    x, y = study.design(u, u)
    assert len(y) == 9
    assert not x[:, :8].any() and not x[:, 16:].any()
    u[0, 0] = .5
    with pytest.raises(ValueError):
        study.design(u, u)


def test_broad_posterior_matches_sequential_updates(data):
    raw = json.loads(Path("artifacts/cl952_body_recheck/priors.json").read_bytes())["broad"]
    for row in data[0]["rows"]:
        q, u = np.asarray(row["ready_q"]), np.asarray(row["ready_u"])
        w, p = np.array(raw["mean"]), np.array(raw["P"]) * study.STEP**2
        for k in range(3):
            moving = np.flatnonzero(np.diff(u[:, k]))
            if not len(moving):
                continue
            for t in range(moving[0]+1, min(60, moving[-1]+10)):
                x = np.zeros(24)
                for i in range(min(t+1, 8)):
                    x[8*k+i] = u[t-i, k] - u[0, k]
                gain = p @ x / (1 + x @ p @ x)
                w += gain * (q[t, k] - q[0, k] - x @ w)
                p -= np.outer(gain, x @ p)
        np.testing.assert_allclose(w, row["initial"][5], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(row["initial"][-2:], row["final"][-2:])


def test_no_future_command_in_opening_score(data):
    for row in data[0]["rows"]:
        z = row["opening"]
        if z is None:
            assert not any(row["hits"])
            continue
        du = np.asarray(z["du"])
        for j, w in enumerate(row["initial"]):
            predicted = np.stack([np.convolve(x, kernel)[:len(du)] for x, kernel in
                                  zip(du.T, np.reshape(w, (3, 8)), strict=True)], axis=1)
            mae = abs(predicted - np.diff(z["enc"], axis=0)).mean(axis=1)
            np.testing.assert_allclose(mae, z["mae"][j], rtol=0, atol=1e-10)


def test_recount_and_matching(data):
    primary, supplement = data
    assert len({r["seed"] for r in primary["rows"]}) == 120
    assert primary["first"]["n"] == primary["first"]["starts"] == 20
    assert primary["all"]["starts"] == 116
    summary = study.report(primary["rows"])
    assert json.loads(json.dumps(summary, default=lambda a: a.tolist())) == {
        k: primary[k] for k in ("first", "all")}
    for r, s in zip(primary["rows"], supplement["rows"], strict=True):
        assert r["seed"] == s["seed"]
        assert r["same"] != r["wrong"]
        for own, wrong in zip(r["same"], r["wrong"], strict=True):
            assert own[0:2] == wrong[0:2]
        for key in ("initial", "final", "hits", "high", "floor", "turns", "issued", "pitch"):
            assert r[key][8] == s[key][15]
        for item in (r, s):
            for k, prefix, floor in (("phases", "hits", "floor"), ("high_phases", "high", "strong")):
                assert item[k][6] == item[prefix]
                assert np.min(item[k], axis=0).tolist() == item[floor]


def test_factorial_and_omissions(data):
    primary, extra = data
    assert list(parts.ROLES) == extra["roles"]
    for p, r in zip(primary["rows"], extra["rows"], strict=True):
        # Both cold initial means match. The active uncertainty is retained differently.
        np.testing.assert_allclose(p["initial"][3], r["initial"][0], rtol=0, atol=1.e-10)
        for k in range(0, 16, 2):
            assert r["initial"][k] == r["initial"][k+1]
    for name in ("first", "all"):
        rows = [r for r in extra["rows"] if name == "all" or r["offer"] == 0]
        actual = parts.summarize(rows)
        assert json.loads(json.dumps(actual, default=lambda a: a.tolist())) == extra[name]
        for j in (0, 7, 11):
            assert actual["min_gain"][j] > 0
            assert actual["min_reduction"][j] > 0
        assert actual["displaced"][0] == 0


def test_first_gains_in_timing_grid(data):
    rows = [r for r in data[1]["rows"] if r["offer"] == 0]
    changed = [r for r in rows if r["hits"][0] != r["hits"][-1]]
    assert [r["seed"] for r in changed] == [167810, 172610]
    assert all(r["changed"][0] == 2 for r in changed)
    former, latter = changed
    assert former["floor"][0] == former["floor"][-1] == 0
    assert all(v[0] == 1 and v[-1] == 2 for v in latter["phases"] + latter["high_phases"])
