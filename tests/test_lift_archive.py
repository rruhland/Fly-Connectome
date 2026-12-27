"""Standalone tests for the CL1759 movement archive and paired reissue."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import lift_archive as fit
from scripts.continual import lift_archive_screen as screen
from scripts.continual import lift_archive_sensitivity as stress


def test_competition_only_within_cell():
    w = np.arange(48.).reshape(4, 4, 3)
    a = np.array([[0, 2, -5, 2], [0, 4, -7, 4]])
    archive = {}
    fit.compete(archive, w, a, np.array([[0, 0], [.5, -.1], [-10, 8], [.2, .1]]))
    assert set(archive) == {(0, 0), (-3, 3)}
    assert archive[-3, 3]["value"] == -6
    np.testing.assert_array_equal(archive[0, 0]["gains"], w[1])
    w[:] = -1
    assert archive[0, 0]["gains"][0, 0] == 12


def test_feedback_is_per_read_and_respects_unmodified_bounds():
    x = np.zeros((3, 35))
    x[:, 0] = [7, 4, 4]
    x[:, 1] = [.1, .02, .06]
    x[:, 2::11] = [[8, 0, -12], [-4, 4, -6], [1, -2, 3]]
    w = fit.emit(np.random.default_rng(8), {}, 0)
    z = fit.rates(x, w)
    np.testing.assert_array_equal(z[0], x)
    np.testing.assert_allclose(z[1:33]+z[33:], np.broadcast_to(2*x, z[1:33].shape))
    np.testing.assert_array_equal(z[:, :2], fit.rates(x[:2], w))
    np.testing.assert_array_equal(z[:, :, :2], np.broadcast_to(x[:, :2], z[:, :, :2].shape))
    assert fit.rates(x[:0], w).shape == (65, 0, 35)


def test_ready_selector_recovers_associated_and_mismatched_laws():
    keys = np.stack((np.zeros((3, 8)), np.ones((3, 8))))
    predicted = np.array([[0., 2., -1.], [0., -1., 3.]])
    choice, values = fit.select(keys, predicted, keys[0])
    np.testing.assert_array_equal(choice, [2, 1, 2])
    np.testing.assert_array_equal(values[0], predicted.mean(axis=0))
    assert fit.select(keys, np.zeros_like(predicted), keys[1])[0].tolist() == [0, 0, 0]
    with pytest.raises(ValueError):
        fit.select(keys, predicted, keys[0, :1])
    s = np.r_[np.ones(24), np.full(576, 99)]
    np.testing.assert_array_equal(fit.key(s), np.tile(np.arange(1, 9), (3, 1)))


def test_double_loss_and_one_retained_motion():
    n = np.broadcast_to([2, 3, 1], (1, 3, 3))
    score = fit.replay_score(n, n, np.ones((1, 3)), np.zeros((3, 4, 3)))
    np.testing.assert_allclose(score, [[0, 1.8, -3.6]])
    grades = np.ones((1, 2, 2, 13, 4), int)
    grades[..., 1:] += 1
    grades[0, 1, 1, 4, 1] = 0
    grades[0, 1, 0, 4, 2] = 1
    ok = np.ones((1, 4), bool)
    assert stress.opportunities(grades, ok)["choices"][0].tolist() == [3]
    ok[0, 3] = False
    assert stress.opportunities(grades, ok)["n"] == 0


def test_perturbed_actuator_keeps_final_gain_and_inputs():
    p = np.arange(142, dtype=float)
    q = fit.response(p, np.random.default_rng(30))
    outside = np.ones(142, bool)
    outside[31:58] = False
    outside[39:58:9] = True
    np.testing.assert_array_equal(q[outside], p[outside])
    assert np.any(p[~outside] != q[~outside])
    np.testing.assert_array_equal(p, np.arange(142))


def test_fixed_archive_fingerprints_and_recount():
    learned, result, sensitivity = [screen.read(p) for p in (fit.FIT, screen.RESULTS, stress.OUT)]
    for path, value in (learned["pins"] | result["pins"] | sensitivity["pins"]).items():
        assert sha256(Path(path).read_bytes()).hexdigest() == value, path
    rows, batch = result["rows"], learned["training"]
    assert len(rows) == 88 and len(batch) == 140
    assert len({b["seed"] for b in batch}) == 70
    assert not {b["seed"] for b in batch} & {r["seed"] for r in rows}
    gains = np.array([[0.]*len(batch)]+[a["advantages"] for a in learned["archive"]]).T
    keys = np.array([b["key"] for b in batch])
    a = np.array(sensitivity["results"])
    np.testing.assert_array_equal(a[:, 0], np.array([r["phases"] for r in rows]))
    for r in rows:
        if r["active"]:
            ids, _ = fit.select(keys, gains, np.asarray(r["key"]))
            assert ids.tolist() == r["choices"][1:]
        else:
            assert all(t is None for t in r["first"])
    for j, name in enumerate(result["roles"]):
        measured = np.stack([a[i, 0, :, :, r["indices"][j]] for i, r in enumerate(rows)])
        report = result["stats"]["all"][name]
        np.testing.assert_array_equal(measured[:, :, 6].sum(axis=0), report["nominal"])
        np.testing.assert_array_equal(measured.min(axis=2).sum(axis=0), report["floor"])


def test_locked_follow_up_route_and_a_single_flip():
    from scripts.continual import lift_archive_exchange as exchange
    from scripts.continual.lift_archive_rule import choose, policies, load

    slow = np.tile(np.r_[.40, np.zeros(7)], 3)
    fast = np.tile(np.r_[.20, .15, .15, np.zeros(5)], 3)
    gains = load()
    np.testing.assert_array_equal(choose(slow), [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(choose(fast), [0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(policies(fast, gains)[1], gains)
    x = np.ones((10, 35))
    base, all_reads, early, late = exchange.splice(x, gains, 4)
    np.testing.assert_array_equal(base[:4], late[:4])
    np.testing.assert_array_equal(base[4:], early[4:])
    np.testing.assert_array_equal(all_reads[:4], early[:4])
    np.testing.assert_array_equal(all_reads[4:], late[4:])
    with pytest.raises(ValueError):
        exchange.splice(x, gains, -1)


def test_follow_up_replay_and_historical_split():
    from scripts.continual import lift_archive_exchange as exchange
    from scripts.continual.lift_archive_exchange import extra, films, contacts

    docs = [screen.read(p) for p in (films.OUT, extra.OUT, contacts.OUT, exchange.OUT)]
    for doc in docs:
        for path, value in doc["pins"].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == value, path
    raw, active, diagnostics, exchange = [d["rows"] for d in docs]
    prior = {r["seed"] for r in screen.read(fit.SOURCE)["rows"]}
    disjoint = {s["film"]["seed"] for s in raw}
    assert len(disjoint) == 48 and not disjoint & prior
    assert len(active) == 3*48
    for row in active:
        assert row["seed"] in disjoint
        a = np.array(row["phases"])
        np.testing.assert_array_equal(a[:, :, 1], a[:, :, 3 if row["fast"] else 0])
    for item, report in zip(diagnostics, exchange, strict=True):
        assert item["seed"] == report["seed"]
        counts = np.array(report["phases"])[:, 6, :2]
        np.testing.assert_array_equal(counts, item["n"])
        if counts[0, 0] != counts[0, 1]:
            assert item["first"] < item["cut"]
            if counts[0, 0] == 0:
                assert item["reason"] == ["slow"]
            if counts[0, 0] > counts[0, 1]:
                assert item["disagreement"] == 2
