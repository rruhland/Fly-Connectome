"""Direct checks of the CL1860 lower bounds, timing and archived predictions."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual import desk_transfer as fit, desk_transfer_score as score


def example(n=12):
    rng = np.random.default_rng(86)
    u = rng.integers(-5, 6, (n, 3)).astype(float)
    q = np.vstack([np.zeros(3), np.cumsum(np.roll(u, 1, axis=0), axis=0)])
    return fit.Tape(u, q)


def small():
    return np.broadcast_to(np.eye(8)[:4, None, :], (4, 3, 8)).copy()


def test_fit_equal_and_opposite():
    v = small()[:, 0]
    y = np.array([-2., 3., 0., 0., 0., 0., 0., 0.])
    plain = fit.solve(np.eye(8), y)
    constrained = fit.solve(np.eye(8), y, v)
    assert plain.objective == 0.
    np.testing.assert_allclose(plain.taps, y)
    assert constrained.objective == constrained.lower == 4.
    assert constrained.mass.sum() == 1.
    np.testing.assert_allclose(constrained.taps, v[1])


def test_read_choice_cannot_explain_whole_path():
    # Each target is one vertex. No stationary mixture is both vertices.
    x = np.eye(8)[[0, 0]]
    y = np.array([0., 1.])
    assert all(fit.solve(x[i:i+1], y[i:i+1], small()[:, 0]).objective == 0. for i in (0, 1))
    assert fit.solve(x, y, small()[:, 0]).lower == 1.


@pytest.mark.parametrize("kind", ["free", "mixture", "delayed"])
def test_unexcited_command_has_no_supported_displacement(kind):
    v = {"free": None, "mixture": small()[:, 1], "delayed": fit.extended(small())[:, 1]}[kind]
    result = fit.solve(np.zeros((3, 8)), np.array([-2., -1., 3.]), v)
    assert result.lower == result.objective == 6.


def test_delayed_support_truncates_without_wrap():
    v = np.ones((1, 3, 8))
    d = fit.extended(v)
    for k, row in enumerate(d):
        np.testing.assert_array_equal(row[:, :k], 0.)
        np.testing.assert_array_equal(row[:, k:], 1.)
    y = np.eye(8)[5]
    delayed = fit.extended(small())
    assert fit.solve(np.eye(8), y, delayed[:, 0]).objective == 0.


def test_next_two_before_intervening_write():
    tape = example()
    x, _ = tape.examples()
    impulses = small()[1]
    np.testing.assert_array_equal(x[0, :, 1:], 0.)
    p = fit.forecast(x, impulses)
    np.testing.assert_array_equal(p[0, 0], 0.)
    np.testing.assert_array_equal(p[0, 1], tape.u[0])
    np.testing.assert_array_equal(p[1, 0], tape.u[0])
    np.testing.assert_array_equal(p[1, 1], tape.u[0]+tape.u[1])


def test_earlier_forecasts_ignore_later_commands_and_receipts():
    tape = example()
    other = fit.Tape(tape.u.copy(), tape.q.copy())
    other.u[6:] *= -2.
    other.q[6:] += 8.
    a = list(fit.chronological([tape, tape], small()))[-1]
    b = list(fit.chronological([tape, other], small()))[-1]
    for key in a[0]:
        np.testing.assert_array_equal(a[0][key], b[0][key])
    for key in a[1]:
        np.testing.assert_array_equal(a[1][key][:6], b[1][key][:6])


def test_reuse_and_freeze_are_distinct():
    a = example()
    b = fit.Tape(a.u, -a.q)
    trial = list(fit.chronological([a, b, a], small(), freeze=1))
    np.testing.assert_array_equal(trial[0][0]["free"], small().mean(0))
    np.testing.assert_array_equal(trial[1][0]["free"], trial[2][0]["frozen"])
    np.testing.assert_array_equal(trial[2][0]["latest"], fit.learn([b], small()))
    assert not np.allclose(trial[2][0]["free"], trial[2][0]["latest"])


def test_shift_preserves_each_completed_movement():
    a, b = example(7), example(21)
    x, y = fit.stack([a, b], shift=True)
    ref, targets = fit.stack([a, b])
    np.testing.assert_array_equal(x, ref)
    np.testing.assert_array_equal(y[0], targets[6])
    np.testing.assert_array_equal(y[7], targets[-1])
    np.testing.assert_array_equal(x[7, :, 1:], 0.)


def test_validation():
    with pytest.raises(ValueError):
        fit.Tape(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        fit.solve(np.zeros((3, 8)), [0., 1., np.nan])
    with pytest.raises(ValueError):
        fit.impulses(np.zeros((0, 3, 8)))
    with pytest.raises(ValueError):
        fit.extended(np.zeros((5, 4, 8)))


@pytest.fixture(scope="module")
def archive():
    data = json.loads(gzip.decompress((score.ROOT/"results.json.gz").read_bytes()))
    practice = json.loads(gzip.decompress(score.ARCHIVE.read_bytes()))
    return data, np.asarray(practice["models"]["broad"]), practice


def test_archive_all_optima_without_solver(archive):
    data, v, _ = archive
    # Construct delayed kernels and design matrices independently of the fitter.
    extended = np.zeros((3, *v.shape))
    for i in range(3):
        extended[i, :, :, i:] = v[:, :, :8-i]
    banks = {"mixture": v, "delayed": extended.reshape(-1, 3, 8)}
    for panel, groups in data["audits"].items():
        for i, audit in enumerate(groups):
            movements = (data["histories"]["desk"][0] if panel == "omit"
                         else data["histories"][panel][i])
            for window, axes in audit.items():
                x, y = [], []
                for k, row in enumerate(movements[10:]):
                    if panel == "omit" and k == i:
                        continue
                    for t, outcome in enumerate(np.diff(row["q"], axis=0)):
                        if window == "early" and t >= 5:
                            break
                        x.append([row["u"][t-j] if t >= j else [0.]*3 for j in range(8)])
                        y.append(outcome)
                for j, rec in enumerate(axes):
                    a, b = np.array(x)[:, :, j], np.array(y)[:, j]
                    np.testing.assert_array_equal(b, rec["y"])
                    for role, result in rec["fits"].items():
                        s = np.asarray(result["witness"])
                        assert abs(s).max() <= 1.
                        if role == "free":
                            np.testing.assert_allclose(a.T @ s, 0., atol=1.e-6)
                            lower = b @ s
                            taps = np.asarray(result["taps"])
                        else:
                            pop = banks[role][:, j]
                            lower = b @ s - np.max((a @ pop.T).T @ s)
                            mass = np.asarray(result["mass"])
                            assert mass.min() >= 0. and abs(mass.sum()-1.) < 1.e-7
                            taps = mass @ pop[result["indices"]]
                            np.testing.assert_allclose(taps, result["taps"], atol=1.e-8)
                        upper = abs(b-a@taps).sum()
                        np.testing.assert_allclose([lower, upper], result["objective"], atol=1.e-6)


def test_all_synthetic_commands_matched_and_switches_local(archive):
    data, _, prior = archive
    for groups in data["histories"].values():
        for group in groups:
            for row, old in zip(group, prior["desk"]["rows"], strict=True):
                np.testing.assert_array_equal(row["u"], old["u"])
    for i, history in enumerate(data["histories"]["switch"]):
        for j, row in enumerate(history):
            k = (i+int(10 <= j < 14)) % 8
            assert row["q"] == data["histories"]["servo"][k][j]["q"]


def test_first_five_scores_and_archive_receipts(archive):
    data, _, prior = archive
    rows = data["histories"]["desk"][0]
    stats = json.loads((score.ROOT/"summary.json").read_text())["forecasts"]["desk"]["later"]
    for role in rows[0]["predictions"]:
        for h in (1, 2):
            values = []
            for row, ref in zip(rows[10:], prior["desk"]["rows"][10:], strict=True):
                np.testing.assert_array_equal(row["q"], ref["q"])
                for j in range(5):
                    y = np.subtract(row["q"][j+h], row["q"][j])
                    values.extend(abs(y-row["predictions"][role][j][h-1]))
            assert abs(np.mean(values)-stats[str(h)][role]["early"]) < 1.e-8


def test_interval_elimination_against_independent_phase_lp():
    from scipy.optimize import linprog
    from scripts.continual.desk_transfer_clock import offsets
    rng = np.random.default_rng(20)
    e = np.vstack([rng.normal(size=(20, 6)), np.zeros((2, 6))])
    s = np.cumsum(rng.uniform(0., .25, e.shape), axis=1)
    s[:, 0] = 0.
    e[:, 0] = 0.
    s[-1] = 0.
    s[-2] = 0.
    e[-2, -1] = 3.
    for allowance in (1., 2.):
        direct = offsets(e, s, allowance)
        for a, b, best in zip(e, s, direct, strict=True):
            # Independent LP over the unknown offset, phase and magnitude.
            design = np.c_[b, np.ones_like(b), np.zeros_like(b)]
            m = np.vstack([design, -design, [1., 0., -1.], [-1., 0., -1.]])
            target = np.r_[a+allowance/2., -a+allowance/2., 0., 0.]
            result = linprog([0., 0., 1.], A_ub=m, b_ub=target,
                             bounds=[(None, None)]*3, method="highs-ds")
            if result.success:
                assert abs(best) == pytest.approx(result.fun)
            else:
                assert result.status == 2 and not np.isfinite(best)


def test_rounding_endpoints_are_inclusive():
    from scripts.continual.desk_transfer_clock import explain
    records = np.array([[0., 0., 1.]])
    exposure = np.zeros_like(records)
    assert explain(records, exposure, 1.)["phase"] == .5
    assert explain(records, exposure, .99999) is None
    assert explain(records*2., exposure, 1.) is None
    assert explain(records*2., exposure, 2.)["width"] == 2.


def test_opening_offset_is_not_a_constant_measurement_bias():
    from scripts.continual.desk_transfer_clock import offsets
    # A constant encoder phase cannot explain a discrepancy growing with time.
    wave = np.array([[0., .1, .3, .7, 1.]])
    assert offsets(8.*wave, wave, 1.) == pytest.approx([7.])
    assert offsets(-8.*wave, wave, 1.) == pytest.approx([-7.])


def test_age_and_delay_use_only_available_writes():
    from scripts.continual.desk_transfer_clock import response
    laws = np.array([[1., 1.1, .4, 1.], [1., 3.1, .4, 1.]])
    ages = np.arange(6)[:, None]-np.arange(5)[None]
    p = response(laws, ages)
    np.testing.assert_array_equal(p[0][ages <= 1.1], 0.)
    np.testing.assert_allclose(p[0, :-2], p[1, 2:])
    assert p[0, 2, 0] > 0.


def test_true_wave_control_and_optimistic_zero_offset_boundaries():
    raw = json.loads(gzip.decompress((score.ROOT/"clock.json.gz").read_bytes()))
    assert len(raw["positive"]) == 8
    for group in raw["positive"]:
        for axis in score.AXES:
            assert group[axis]["compatible"][0][0] == 8
    for rec in raw["exact"]["delayed"].values():
        successes = [x[0] for x in rec["shoulder"]["witnesses"] if x[0]["offset"] == 0.]
        assert len(successes) == 5
        for option in successes:
            assert option["width"] == pytest.approx(1.)
            assert option["phase"] == pytest.approx(.5)


def test_population_limits_at_third_read(archive):
    data, models, _ = archive
    hi = np.array(data["audits"]["desk"][0]["early"][0]["hi"]).reshape(8, 5)
    for i, row in enumerate(data["histories"]["desk"][0][10:]):
        ceiling = (models[:, 0, :3] @ np.array(row["u"])[2::-1, 0]).max()
        assert ceiling == pytest.approx(hi[i, 2])
        assert row["q"][3][0]-row["q"][2][0] == 1. > ceiling
        assert row["predictions"]["free"][2][0][0] == pytest.approx(0.)
    assert sum(hi[:, 2] < 0) == 7


def test_exhaustive_nominal_phase_check(archive):
    """No strict phase match hidden behind the first inclusive witness."""
    from scripts.continual.desk_transfer_clock import draw, response, TICK
    data, _, old = archive
    # Reproduce the original RNG consumption without the simulator dependency.
    rng = np.random.default_rng(1849000)
    params = []
    for picks in old["ids"]:
        params.append(draw(rng))
        np.testing.assert_array_equal(rng.choice(len(old["training"]), 8, replace=False), picks)
        rng.uniform(-30., 30., (8, 4, 3))
    laws = np.concatenate([np.array(params)[:, :, 0]]*3)
    laws[:, 1] += np.repeat(np.arange(3), 256)
    ages = (np.arange(6)[:, None]-np.arange(5)[None])*TICK
    v = response(laws, ages/TICK)
    for i, row in enumerate(data["histories"]["desk"][0][10:]):
        y = np.array(row["q"])[:6, 0]
        e = y - v @ np.array(row["u"])[:5, 0]
        assert np.ptp(e, axis=1).min() >= 1.-1.e-8
        assert np.ptp(e[:256], axis=1).min() > 1.+1.e-8
