"""Independent chronology, normal-equation and grouped scoring checks for CL819."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import phase_transfer as study


def test_pair_order_clipping_and_observation_clock():
    # First axis starts at the upper stop. The first positive request clips.
    ref = np.zeros((5, 5))
    ref[0, 1] = study.HIGH[0]
    u = np.zeros((5, 6))
    u[:, 1] = [.3, -.1, -.2, -.3, -.4]
    for j in range(1, 5):
        ref[j] = ref[j-1]
        ref[j, 1] = min(study.HIGH[0], ref[j, 1] + u[j-1, 1] * study.STRIDE)
    q = np.zeros_like(ref)
    q[:, 1] = np.deg2rad([1, 1, 2, 3, 5])
    rows = study.point_rows(dict(obs=[[False, None, a, b] for a, b in zip(q, ref)], actions=u))
    np.testing.assert_allclose(rows.y[:, 0], [1., 3.])
    expected = np.zeros((2, 16))
    expected[0, 8] = -.1
    expected[1, [0, 8, 9]] = [-.2, -.3, -.1]
    np.testing.assert_allclose(rows.x[:, 0], np.rad2deg(study.STRIDE * expected))


def test_confidence_and_desk_projection():
    rng = np.random.default_rng(819)
    table = study.Rows(rng.normal(size=(41, 3, 16)), rng.normal(size=(41, 3)))
    desk = study.Rows(rng.normal(size=(20, 3, 16)), rng.normal(size=(20, 3)))
    desk.x[:, :, 8:] = 0.
    prior = study.start() + study.evidence(table)
    delta = study.evidence(desk)
    banks = study.incoming(prior, delta)
    np.testing.assert_allclose(banks["confidence"].solve(), prior.solve(), atol=1e-12)
    np.testing.assert_array_equal(banks["confidence"].gram, banks["carry"].gram)
    np.testing.assert_allclose(banks["rotated"].rhs - prior.rhs, delta.rhs[[1, 2, 0]], atol=1e-12)
    projected = study.desk_projection(prior)
    small = study.evidence(study.Rows(desk.x[:, :, :8], desk.y))
    np.testing.assert_allclose((projected + small).solve(), banks["carry"].solve()[:, :8], atol=1e-12)


@pytest.mark.parametrize("scale", [1., study.RATIO])
def test_forward_replay_matches_augmented_least_squares(scale):
    # Independent least-squares design on a physical time prefix. No current
    # or future target is allowed to change the prediction.
    a, b, drops, _ = study.inputs()
    source, held = study.table(a[0]), study.table(b[0])
    first, prefix, second, both = drops[0][2]
    np.testing.assert_array_equal(both.x[:, :, 8:], 0.)
    assert len(prefix.x) == len(first.x) + 30
    np.testing.assert_array_equal(both.x[len(prefix.x):], second.x)
    rows = held[np.any(held.x, axis=(1, 2))]
    base = study.start() + study.evidence(source, scale)
    transfer = study.evidence(both)
    actual = study.prequential(rows, base, transfer, scale)
    for i in (0, 4, len(rows.x)-1):
        for axis in range(3):
            x = np.vstack([.5 * np.eye(16), scale * source.x[:, axis],
                           both.x[:, axis], scale * rows.x[:i, axis]])
            y = np.r_[.5 * study.PRIOR, scale * source.y[:, axis],
                      both.y[:, axis], scale * rows.y[:i, axis]]
            coef = np.linalg.lstsq(x, y, rcond=None)[0]
            expected = abs(rows.x[i, axis] @ coef - rows.y[i, axis])
            assert actual["carry"][i, axis] == pytest.approx(expected, abs=1e-10)


def test_registered_coverage_gates_and_grouping():
    saved = json.loads((study.ROOT / "results.json").read_text())
    for path, digest in saved["hashes"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == digest
    for name in ("raw", "normalized", "shifted"):
        results = saved[name]
        assert not results["passed"]
        for stage in study.STAGES:
            stats = results["summary"][stage]
            assert stats["covered"] == 24
            assert stats["groups"] == (8 if stage == "return" else 24)
            assert not stats["passed"]
            assert stats == study.summarize(results["records"], stage)
    raw = saved["raw"]
    assert raw["summary"]["first"]["effects"]["reset"]["worse"] == 24
    assert raw["summary"]["second"]["full_five"] == 23
    rows = [r["return"]["windows"]["early"] for r in raw["records"]]
    net = np.array([r["reset"] - r["carry"] for r in rows]).reshape(3, 8).mean(axis=0)
    result = raw["summary"]["return"]["effects"]["reset"]
    assert result["improved"] == sum(net > 0) == 3
    assert result["worse"] == sum(net < 0) == 5
    assert result["trimmed"] == pytest.approx(np.sort(net)[:-1].mean())


def test_table_midpoint_already_observed():
    # The estimate after write two may use the intervening encoder sample.
    # With constant measured velocity it predicts the final reading exactly.
    q = np.arange(5)[:, None] * np.array([0., .01, .01, .01, 0.])
    u = np.full((5, 6), .1)
    refs = np.arange(5)[:, None] * (.1 * study.STRIDE) * np.ones((1, 5))
    point = dict(obs=[[False, None, a, b] for a, b in zip(q, refs)], actions=u)
    got = study.midpoint_checks([dict(complete=True, points=[point])], 0)
    assert got["early"]["linear"] == pytest.approx(0., abs=1e-12)
    assert got["all"]["hold"] == pytest.approx(np.rad2deg(.01))
