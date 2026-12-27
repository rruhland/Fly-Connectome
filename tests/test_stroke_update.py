"""CL1859. Keep early movement, later learning and native grading separate."""
import json

import numpy as np
import pytest

from scripts.continual import stroke_update as player
from scripts.continual import stroke_update_native as native
from scripts.continual import stroke_update_score as score
from scripts.continual import stroke_update_slide as slide
from scripts.continual import stroke_update_slide_score as diagnosis


class Plane:
    def tangent(self, q):
        return np.vstack((np.eye(3, 5), np.zeros((3, 5))))


@pytest.fixture()
def limits():
    return np.array([[.05]*5, [-.7]*5, [.7]*5])


def context(gap=.1):
    return (np.zeros((47, 5)), 21., np.zeros(5), np.array([0., 1., 0.]),
            np.array([gap, 0., 0.]), np.ones(player.WIDTH))


def test_missing_camera_is_no_lesson():
    assert player.discrepancy(context(), [[None, None]]*12, None, None) is None
    h = player.History(player.Error())
    h.learn(context(), None)
    h.learn(None, None)
    assert all(m.n == 0 for m in h.models.values())


def test_ridge_matches_batch_and_predicts_tangent_only():
    rng = np.random.default_rng(1859)
    x = rng.normal(size=(60, player.WIDTH))
    y = rng.normal(scale=.012, size=(60, 3))
    m = player.Error()
    for a, b in zip(x, y):
        m.learn(a, b)
    w = np.linalg.solve(x.T@x+8.*np.eye(player.WIDTH), x.T@y)
    yhat = x[0]@w
    yhat[1] = 0.
    np.testing.assert_allclose(m.read(x[0], np.array([0., 1., 0.])), yhat, atol=1.e-12)


def test_large_lesson_and_output_bounded():
    m = player.Error()
    ctx = context()
    m.learn(ctx[-1], np.array([100., -15., 100.]))
    assert abs(m.cross).max() == .1
    assert np.linalg.norm(m.read(ctx[-1], ctx[3])) == pytest.approx(.05)


def test_carry_and_reset_are_independent():
    prior = player.Error()
    ctx = context()
    prior.learn(ctx[-1], np.array([.01, .0, .0]))
    history = player.History(prior)
    old = history.predict(ctx)
    assert not old['cold'].any()
    history.learn(ctx, np.array([0., .0, .02]))
    updated = history.predict(ctx)
    assert updated['carry'][2] > 0.
    np.testing.assert_array_equal(updated['wrong'], -updated['carry'])
    np.testing.assert_array_equal(updated['carry'], updated['reset'])
    history.start()
    np.testing.assert_array_equal(history.predict(ctx)['reset'], old['carry'])
    np.testing.assert_array_equal(history.predict(ctx)['fixed'], old['carry'])
    np.testing.assert_array_equal(history.predict(ctx)['carry'], updated['carry'])
    assert prior.n == 1


@pytest.mark.parametrize('gap', [.0, .064, .065])
def test_inside_forecast_preserves_exact_motion(gap, limits):
    tape = np.zeros((46, 5))
    assert player.issue(context(gap), np.zeros(3), tape, limits, None) is tape
    unchanged, residual = slide.command(context(gap), np.zeros(3), tape, None, limits, None)
    assert residual is None and unchanged is tape


def test_first_write_direction_and_drive(limits):
    tape = np.zeros((46, 5))
    tape[17:, 2] = .03
    updated = player.issue(context(), np.zeros(3), tape, limits, Plane())
    assert updated[0, 0] > 0.
    np.testing.assert_array_equal(updated[16:], tape[16:])
    np.testing.assert_array_equal(updated[:, 1:], tape[:, 1:])
    assert abs(updated).max() <= .8


def test_prediction_can_change_initial_decision(limits):
    tape = np.zeros((46, 5))
    ctx = context(.060)
    assert player.issue(ctx, np.zeros(3), tape, limits, Plane()) is tape
    new = player.issue(ctx, np.array([.02, .0, .0]), tape, limits, Plane())
    assert not np.array_equal(new, tape)


def test_position_and_rate_constrain_displacement(limits):
    refs, t, *_ = context()
    refs[20:, 0] = limits[2, 0]
    tape = np.zeros((46, 5))
    tape[5, 1] = -.8
    w, lo, hi = player.pulse(t, refs, tape, limits)
    assert w.sum() == pytest.approx(1.)
    assert hi[0] == lo[1] == 0.
    assert player.pulse(7., refs, tape, limits) is None


def test_collapse_only_identical_commands(limits):
    commands = dict.fromkeys(player.ROLES, np.zeros((46, 5)))
    commands['carry'] = commands['base'].copy()
    commands['carry'][0, 0] = 1.e-8
    keys, batch = native.collapse(commands, np.zeros(5), limits)
    assert len(batch) == 2
    assert keys['base'] != keys['carry']
    assert keys['grid_carry'] == keys['grid_base']


def test_stops_at_recovery():
    p = dict(obs=list(range(90)))
    assert native.window(p, 40, dict(tick=205, recovery=209)) == [40, 41, 42, 43]


def test_first_five_grouped_by_panel_and_start():
    rows = [dict(key='624-0')]*9+[dict(key='651-0')]*3
    assert len(score.early(rows, 5)) == 8
    assert len(score.early(rows, 1)) == 2


def test_omission_uses_whole_start():
    rows = [dict(key=k, j=j, wins=[[0, 1]], hits=[[0, 1]], q=[[[0.]*5]*5]*2,
                 steps=[5, 5], measured=5, tapes=[[[.1]*5]*4, [[0.]*5]*4], index=dict(a=1, b=0))
            for k, j in [('624-0', 1), ('624-0', 2), ('651-0', 1)]]
    c = score.contrast(rows, 'a', 'b')
    assert c['net'] == 3 and c['omit'] == 1 and c['first_write'] == 3


def test_diagnostic_removes_depth_component():
    approach = [0., .03, .5, .04, 0., .1, 0., 0., -1., 0.]
    assert diagnosis.projected_radius(approach) == pytest.approx(.05)


@pytest.mark.parametrize('plan,lock', [(native.PLAN, native.LOCK), (slide.PLAN, slide.LOCK)])
def test_protocol_lock(plan, lock):
    assert native.digest(plan) == lock


@pytest.mark.parametrize('trials,result', [(native.TRIALS, native.RESULT), (slide.OUT, slide.RESULT)])
def test_released_contrasts(trials, result):
    data = native.read(trials)
    report = json.loads(result.read_bytes())
    assert report['pins'][str(trials)] == native.digest(trials)
    assert score.report(data['rows']) == report['full']
    for prefix, name in [('', 'continuous'), ('grid_', 'grid')]:
        assert score.gates(report['full'][name]) == report['criteria'][name]
        for row in data['rows']:
            if row['length'] <= 4:
                assert all(row['index'][prefix+k] == row['index'][prefix+'base'] for k in player.ROLES)
                assert row['label'] is None


def test_paired_decisions_in_plot():
    from scripts.continual import stroke_update_figure as plot

    detail = json.loads(plot.DETAIL.read_bytes())
    assert all(native.digest(k) == v for k, v in detail['pins'].items())
    assert plot.rows(native.read(slide.OUT)['rows']) == detail['rows']


@pytest.mark.parametrize('path', [native.TRIALS, slide.OUT])
def test_common_history_counts_are_prequential(path):
    data = native.read(path)
    first, _ = data['practice']
    panel, game = None, None
    across, within = 0, 0
    for r in data['rows']:
        if r['panel'] != panel:
            panel, across = r['panel'], 0
        if r['key'] != game:
            game, within = r['key'], 0
        assert r['n'] == dict(fixed=first, reset=first+within, carry=first+across, cold=across)
        if r['label'] is not None:
            across += 1
            within += 1


def test_historical_lost_win_and_cross_motion():
    d = json.loads(slide.RESULT.read_bytes())['slip']
    assert d['n'] == 11
    assert d['cross_dominates'] == sum(r['cross'] > abs(r['radial']) for r in d['cases'])
    for r in d['cases']:
        expected = np.hypot(r['expected'][0]-r['radial'], r['cross'])
        assert r['expected'][1] == pytest.approx(expected)
