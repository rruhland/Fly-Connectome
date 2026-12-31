"""CL2039. Verify measurement boundaries, equivalent practice and exact scoring."""
import numpy as np
import pytest

from scripts.continual import response_rate39 as rate, response_rate39_fit as training
from scripts.continual import response_rate39_practice as practice
from scripts.continual import field_court as c
from scripts.continual import pitch_echo
from scripts.continual.pitch_field import common_heights, streak

bank = practice.bank


def test_static_parity_and_ablation():
    rng = np.random.default_rng(39)
    n = 12
    w = rng.normal(size=(n, 36))
    states = [rng.normal(size=(n, 3)) for _ in range(4)]
    sight = [rng.normal(size=n) for _ in range(2)]
    static = np.load(bank.dev.STATIC, allow_pickle=False)["params"]
    expected = pitch_echo.Readout(static, n, recursive=False).apply(
        w, *states, *sight, np.ones(n, bool))
    x = rate.start(static)
    y = rate.modify(x, rng.uniform(-1., 1., n), w, *states, *sight)
    np.testing.assert_array_equal(y, expected)
    x[:4] += 1.
    x[36:] -= .6
    disabled = rate.modify(x, np.zeros(n), w, *states, *sight)
    np.testing.assert_array_equal(disabled, expected)
    assert not np.array_equal(rate.modify(x, np.ones(n), w, *states, *sight), expected)


def test_common_history_dropout():
    data = bank.Bank.read("practice")
    ix = training.select(training.candidates(data), np.random.default_rng(42))
    assert len(ix) == 32 and data.dropped[ix].sum() == 8
    assert not data.timing[data.dropped].any()
    base = bank.live.prior.player("curve")
    assert (data.weights[data.dropped] == base.weights()).all()
    assert (data.state[data.dropped] == base.estimate().values()).all()
    assert not np.intersect1d(data.seed, bank.Bank.read("screen").seed).size


def test_response_continuum_and_boundaries():
    values = np.stack([bank.profile(j) for j in range(390100, 390116)])
    assert np.all(values[:, :, :, -1] == values[:, :1, :, -1])
    assert np.unique(values[:, 2, 1, 0]).size > 8
    assert not np.array_equal(bank.profile(390100), bank.profile(390100, "test"))
    assert bank.profile(390100, "desk") is None
    with pytest.raises(ValueError):
        bank.profile(390100, "oracle")


def test_batched_maxima_match_dense_grader():
    data = bank.Bank.read("pilot").take(np.arange(22))
    scores, u, q, _, (dense, on) = practice.play(data, practice.initial(), data.timing, trace=True)
    world = practice.delivery.sim.Court(data.params, data.kernels)
    np.testing.assert_array_equal(dense, world.advance(u[:, 1:], dense=True))
    for i in range(len(scores)):
        stop = max((k+1 for k, state in enumerate(on[i]) if state), default=0)
        samples = dense[i, :stop]
        hits = c.contacts(samples)
        heights = common_heights(samples, c)
        assert streak(hits, heights, .045) == scores[i, 1]
        assert streak(hits, heights, .050) == scores[i, 2]


def test_compact_and_separate_grades_agree():
    data = bank.Bank.read("pilot")
    rng = np.random.default_rng(390101)
    p = practice.initial()+rng.normal(size=(2, rate.DIM))
    small = data.take(np.arange(18))
    larger = data.take(np.tile(np.arange(18), 2))
    a = np.vstack([practice.play(small, w, small.timing) for w in p])
    b = practice.play(larger, np.repeat(p, 18, axis=0), larger.timing)
    np.testing.assert_array_equal(a, b)


def test_equal_practice_and_no_signal_in_cold_roles():
    from scripts.continual import response_rate39_screen as screen
    models = screen.models()
    assert all(v.shape == (48,) for v in models.values())
    with (np.load(bank.ROOT / "conditional.npz") as conditional,
          np.load(bank.ROOT / "unconditional.npz") as unconditioned):
        assert conditional["indices"].shape == (144, 32)
        np.testing.assert_array_equal(conditional["indices"], unconditioned["indices"])
        np.testing.assert_array_equal(conditional["means"][0], practice.initial())
        np.testing.assert_array_equal(unconditioned["means"][0], practice.initial())
    data = bank.Bank.read("screen")
    with np.load(bank.ROOT / "screen-out.npz") as scored:
        assert screen.review(data, dict(scored))["paired"]
        for role in ("reversed", "zero"):
            np.testing.assert_array_equal(scored[role][data.dropped], scored["conditional"][data.dropped])


def test_earlier_experience_only():
    from scripts.continual import response_rate39_live as live
    from scripts.continual import response_rate39_report as report
    for body in ("test", "desk"):
        history, count = report.read(body)
        assert 0 < count <= 192*len(live.ROLES)
        for role, entries in history.items():
            learned, updates, sign = live.ROLES[role]
            for i in range(24):
                estimator = live.live.prior.player("curve")
                prior = None
                for r in entries[i::24]:
                    if r["j"] == 0:
                        assert r["command"] == history[learned][i]["command"]
                    assert r["applied"] == sign*(prior or 0.)
                    assert r["before"] == estimator.save()
                    if prior is None and sign:
                        prior = r["inferred"]
                    if updates:
                        estimator = live.live.prior.advance(estimator, {"reading": r["reading"]})
                    assert r["after"] == estimator.save()


def test_set_omission_rejects_single_favorable_room():
    from scripts.continual import response_rate39_report as report
    baseline = [dict(i=i, j=0, combined=1, combined50=1, strict=1, power=1, command=[], clearance=[])
                for i in range(24)]
    variant = [dict(r) for r in baseline]
    variant[23]["combined"] = 2
    result = report.contrast(variant, baseline)
    assert result["combined"]["pairs"] == 1
    assert result["combined"]["omitted"] == 0


def test_serialized_summary_and_paired_scores():
    import json
    from scripts.continual import response_rate39_report as report
    saved = json.loads((bank.ROOT / "summary.json").read_bytes())
    for body in ("test", "desk"):
        history, _ = report.read(body)
        for rows in history.values():
            for r in rows:
                hits = r["hits"][:len(r["clearance"])]
                assert streak(hits, r["clearance"], .045) == r["combined"] <= r["power"]
                assert streak(hits, r["clearance"], .050) == r["combined50"] <= r["strict"]
        assert report.evaluate(body) == saved[body]
    assert report.decision(saved) == saved["decision"]
