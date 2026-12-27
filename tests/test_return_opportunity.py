"""CL1868. Control independence, command precision and paired evidence."""
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from scripts.continual import return_opportunity as policy
from scripts.continual import return_opportunity_score as score


@pytest.fixture()
def limits():
    return np.array([[.05]*5, [-.7]*5, [.7]*5])


class Synthetic:
    def pose(self, q):
        return np.array([[0., 0., 0., 0., 1., 0.]])

    def tangent(self, q):
        # Positive wrist pitch raises the normal and translates the center.
        center = np.eye(3, 5)*.30
        center[1, 3] = .12
        face = np.zeros((3, 5))
        face[2, 3] = face[0, 4] = 1.
        return np.vstack([center, face])


def test_axes_in_tangent_plane():
    n = np.array([.6, .8, 0.])
    a, b, c, d = policy.axes(n)
    assert a[2] > 0. and c[0] > 0.
    np.testing.assert_array_equal([a, c], [-b, -d])
    np.testing.assert_allclose(np.array([a, c, n]) @ np.array([a, c, n]).T, np.eye(3), atol=1.e-12)
    with pytest.raises(ValueError):
        policy.axes(np.array([0., 0., 1.]))


def test_tilt_about_ball_reduces_lost_depth():
    J = Synthetic().tangent(None)
    normal, up = np.eye(3)[1:]
    gap = .025*up
    bounds = -.2*np.ones(5), .2*np.ones(5)
    p, w = (policy.tilt(J[:3], J[3:], normal, gap, bounds, up, k) for k in policy.KINDS)
    depth = gap@J[3:] - normal@J[:3]
    assert abs(depth@p) < .1*abs(depth@w)
    assert p[1] < 0 < p[3]
    assert not w[:3].any()
    assert p[3] > .045 and w[3] > .045


def test_motion_cannot_exhaust_an_axis():
    J = Synthetic().tangent(None)
    normal, up = np.eye(3)[1:]
    lo, hi = np.full(5, -.2), np.full(5, .2)
    hi[3] = .005
    w = policy.tilt(J[:3], J[3:], normal, up, (lo, hi), up, 'wrist')
    assert w[3] == .005
    assert np.all(hi[:3] == .2)
    with pytest.raises(ValueError):
        policy.tilt(J[:3], J[3:], normal, up, (lo, hi), up, 'bad')


def test_short_history_never_uses_later_revision():
    base = np.zeros((46, 5))
    roles, info = policy.alternatives(base, None, None, None, None, None, False)
    assert not info and all(v is base for v in roles.values())


def test_unchanged_without_estimated_meeting(limits, monkeypatch):
    monkeypatch.setattr(policy.stroke, 'context', lambda *args: None)
    base = np.zeros((46, 5))
    roles, info = policy.alternatives(base, None, None, limits, None, None, True)
    assert not info and all(v is base for v in roles.values())


def test_early_pulse_retains_drive_and_changes_quantized_commands(limits, monkeypatch):
    normal, up = np.eye(3)[1:]
    ctx = np.zeros((47, 5)), 21., np.zeros(5), normal, .025*up, None
    monkeypatch.setattr(policy.stroke, 'context', lambda *args: ctx)
    base = np.zeros((46, 5))
    ref = np.zeros(5)
    roles, info = policy.alternatives(base, None, ref, limits, Synthetic(), None, True)
    assert info['time'] == 21. and roles['pivot_up'][0, 3] > 0.
    for v in roles.values():
        np.testing.assert_array_equal(v[16:], base[16:])
        assert abs(v).max() <= .8
    idx, batch = policy.unique(roles, ref, limits)
    assert idx['base'] != idx['pivot_up'] != idx['wrist_up']
    counts = np.cumsum(batch*limits[0], axis=1)/policy.encoder.PERIOD
    np.testing.assert_allclose(counts, np.rint(counts), atol=1.e-9, rtol=0.)
    assert not base.any()


def test_identical_after_rounding_only(limits):
    choices = dict.fromkeys(policy.ROLES, np.zeros((46, 5)))
    choices['pivot_up'] = choices['base'].copy()
    choices['pivot_up'][-1, 1] = .001
    idx, batch = policy.unique(choices, np.zeros(5), limits)
    assert len(batch) == 1
    choices['pivot_up'][-1, 1] = .1
    idx, batch = policy.unique(choices, np.zeros(5), limits)
    assert len(batch) == 2 and idx['pivot_up'] == 1


def example(key='914-1'):
    return dict(key=key, panel=int(key.split('-')[0]), j=1, index=dict(dict.fromkeys(policy.ROLES, 0),
                pivot_up=1), hits=[[True, True]]*3, wins=[[False, True]]*3, continuous_base=False,
                extra=dict(names=['base', 'pivot_up'], rounded=[[False, True] for _ in policy.HEIGHTS],
                           continuous=[[False, True] for _ in policy.HEIGHTS]))


def test_one_unchanged_grid_action_at_every_height():
    row = example()
    assert score.validate_extra(row) == 30
    assert score.durable(row, 'pivot_up')
    assert not score.durable(row, 'base')
    row['extra']['rounded'][6][1] = False
    assert not score.durable(row, 'pivot_up')


@pytest.mark.parametrize('resolution', ['rounded', 'continuous'])
def test_cannot_claim_if_baseline_already_won_or_challenger_missed(resolution):
    row = example()
    row['extra'][resolution][0][0] = True
    assert not score.durable(row, 'pivot_up')
    row['extra'][resolution][0][0] = False
    row['extra'][resolution][8][1] = False
    assert not score.durable(row, 'pivot_up')


def test_missing_recheck_and_wrong_association_fail():
    row = example()
    bad = deepcopy(row)
    bad['extra'] = {}
    with pytest.raises(AssertionError):
        score.validate_extra(bad)
    row['extra']['names'][1] = 'wrist_up'
    with pytest.raises(AssertionError):
        score.validate_extra(row)


def test_union_never_mixes_directions_across_heights():
    row = example()
    row.update(wins=[[False, True, False], [False, False, True], [False, True, False]], extra={})
    row['index']['pivot_down'] = 2
    assert score.validate_extra(row) == 0
    result = score.ceiling([row], 'pivot')
    assert result['nominal'] == 1 and result['stable'] == 0


def test_threshold_requires_three_different_games_across_panels():
    rows = [example(), example(), example('1102-1')]
    assert not score.ceiling(rows, 'pivot')['threshold']
    rows.append(example('914-2'))
    assert score.ceiling(rows, 'pivot')['threshold']
    assert not score.ceiling(rows, 'wrist')['threshold']
    assert list(score.early(rows, 1)) == [0, 2, 3]


def test_study_lock():
    assert sha256(policy.PLAN.read_bytes()).hexdigest() == policy.LOCK


def test_motion_uses_shortest_common_interval_and_all_axes():
    ref = np.arange(6)[:, None]*np.ones((1, 5))*.002
    ref[-1] = 100.
    row = example()
    row.update(steps=[6, 5], q=[ref.tolist(), ref[:5].tolist()],
               tapes=[(ref*2.).tolist()]*2)
    movement = score.movement([row], 'base')
    assert movement['measured']['rms'] == pytest.approx(.12)
    assert movement['measured']['ticks'] == movement['issued']['ticks'] == 4
    np.testing.assert_allclose(movement['measured']['peak'], [.12]*5)
    assert movement['issued']['rapid_total'] == 0


def test_bound_removing_most_favorable_game():
    rows = [example(), example(), example('914-2'), example('1102-1')]
    rows[-1].update(wins=[[True, False]]*3, extra={})
    for row in rows:
        commands = np.zeros((2, 46, 5))
        commands[1, 2, 3] = .2
        row.update(tapes=commands.tolist(), steps=[16, 16], q=np.zeros((2, 16, 5)).tolist(),
                   measured=11, exit=[[None, 0.]]*2)
    result = score.summarize(rows, 'pivot_up', False)
    assert result['gains'] == 3 and result['losses'] == 1
    assert result['first'] == 2 and result['five'] == 3
    assert result['net'] == 2 and result['omit'] == 0


def test_direction_effects_use_signed_axis_with_both_departures():
    row = example()
    actions = np.zeros((2, 46, 5))
    actions[1, 3, 3] = .25
    approach = np.zeros((2, 19))
    approach[:, 8] = -1.
    approach[1, 9] = -.05
    row.update(steps=[25, 25], measured=20, q=np.zeros((2, 25, 5)).tolist(),
               tapes=actions.tolist(), approach=approach.tolist(),
               exit=[[.1, 1., 0., 3., 2.], [.1, 1., 0., 3., 2.5]])
    effect = score.steering([row], 'pivot_up')
    assert effect['normal_follows'] == effect['exit_follows'] == 1
    assert effect['component_change_m_s'] == .5
    row['hits'][0][0] = False
    assert score.steering([row], 'pivot_up')['paired_exits'] == 0


def test_preserved_rechecks_match_archived_aggregate():
    import json
    if not policy.RESULT.exists():
        pytest.skip('No archived CL1868 grades available')
    data = score.read(policy.OUT)
    result = json.loads(policy.RESULT.read_text())
    checks = sum(1+3*len(r['tapes'])+score.validate_extra(r) for r in data['rows'])
    assert checks == data['checks'] == result['checks']
    assert all(score.digest(k) == v for k, v in result['pins'].items())
    assert len({score.record(r) for r in data['rows']}) == result['full']['n']
    for kind in policy.KINDS:
        assert score.ceiling(data['rows'], kind) == result['full']['ceiling'][kind]
    for name in policy.ROLES:
        s = result['full']['directions'][name]
        assert s['net'] == s['gains']-s['losses']
        assert s['legal'] == int(score.grade(data['rows'], name)[:, 0].sum())
