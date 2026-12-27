"""CL1879 observed onset, common prefixes and durable award comparisons."""
import json
from hashlib import sha256

import numpy as np
import pytest

from scripts.continual import radial_reach as p
from scripts.continual import radial_reach_drive as d
from scripts.continual import radial_reach_score as s
from scripts.continual import radial_reach_drive_score as ds


class Arm:
    def pose(self, positions):
        return np.array([[-.24*q[0], 0., 0., q[0]+q[4], 1., 0.] for q in positions])

    def tangent(self, q):
        j = np.zeros((6, 5))
        j[0, 0], j[0, 3] = -.24, -.15
        j[3, [0, 3, 4]] = 1., -.35, 1.
        return j


def prefix(speed):
    return np.r_[0., np.cumsum(speed*p.PROFILE)/60.]


def test_onset_direction_and_reset():
    history = p.Travel()
    a, b = history.update(prefix(2.6), 1.), history.update(prefix(-2.4), -1.)
    assert a['carry'] == pytest.approx(2.6)
    assert b['carry'] == pytest.approx(2.5)
    assert b['clear'] == pytest.approx(2.4)
    assert b['constant'] == a['constant']
    assert b['frozen'] == a['frozen']
    assert b['recent'] < 2.4
    assert history.n == 2
    with pytest.raises(ValueError):
        history.update(prefix(2.5)[:-1], 1.)


def test_pan_caps_do_not_extrapolate_past_goal():
    q = np.array([-1., 0, 0, 0, 0])
    assert p.lag(q, prefix(-2.6), 20., 4.16) == 0.
    assert p.lag(q, prefix(-2.6), 20., 2.6) < -.1
    assert p.lag(-q, prefix(2.6), 20., 2.6) == -p.lag(q, prefix(-2.6), 20., 2.6)


def test_outward_warning_rejects_vertical_or_inward():
    for gap in ([.055, 0., .065], [-.09, 0., 0.], [.01, 0., 0.]):
        delta, _ = p.adjustment(Arm(), np.zeros(5), gap, -1., -.1, 'carry')
        assert not delta.any()


def test_changed_joints_and_mirrored_direction():
    deltas = {k: p.adjustment(Arm(), np.zeros(5), [.045, 0., 0.], -1., -.1, k)[0]
              for k in p.ROLES}
    assert deltas['carry'][3] < 0 and deltas['carry'][4] < 0
    assert not deltas['carry'][:3].any()
    assert not deltas['roll'][:4].any()
    assert deltas['flex'][4] == 0.
    assert deltas['pan'][0] < 0 and not deltas['pan'][1:].any()
    np.testing.assert_array_equal(deltas['mirror'], -deltas['carry'])


def test_no_learning_on_short_or_pressureless_history(monkeypatch):
    history = p.Travel()
    base = np.zeros((46, 5))
    ctx = None, 21., np.zeros(5), None, np.ones(3), None
    monkeypatch.setattr(p.optical, 'context', lambda *args: ctx)
    for flag in (False, True):
        choices, _ = p.movements(history, None, np.zeros(5), None, base, None, None, None, flag)
        assert history.n == 0
        assert all(v is base for v in choices.values())


def test_common_first_eight_and_grid(monkeypatch):
    limits = np.array([[.086]*5, [-1.7]*5, [1.7]*5])
    ctx = None, 20., np.array([-1., 0, 0, 0, 0]), None, np.array([.045, 0., 0.]), None
    monkeypatch.setattr(p.optical, 'context', lambda *args: ctx)
    base, origin = np.zeros((46, 5)), np.zeros(5)
    choices, _ = p.movements(p.Travel(), None, origin, limits, base, prefix(-2.6), Arm(), None, True)
    ix, tapes = p.pack(choices, origin, limits, True)
    assert ix['carry'] and not ix['frozen']
    assert np.max(abs(tapes)) <= .8
    assert not tapes[:, :p.K].any()
    counts = np.cumsum(tapes*limits[0], axis=1)/p.grid.PERIOD
    np.testing.assert_allclose(counts, counts.round(), rtol=0., atol=1.e-9)


def test_new_drive_preserves_displacement_while_reversing():
    step = np.full(5, .086)
    delta = np.array([0., 0., 0., -.14, -.08])
    u = [d.command(np.zeros((46, 5)), delta, 22, step, k) for k in ('carry', 'still', 'reverse')]
    for v in u:
        assert not v[:8].any()
        np.testing.assert_allclose(v[:22, 3].sum()*step[3], delta[3])
        assert np.max(abs(v)) <= .8
    assert u[0][21, 3] > 0 > u[-1][21, 3]
    assert u[1][22, 3] == 0.


def example():
    return dict(index=dict(base=0, carry=1), raw_index=dict(base=0, carry=1), raw_base=False,
                wins=[[False, True] for _ in range(9)], raw_wins=[[False, True] for _ in range(9)])


@pytest.mark.parametrize('key', ['wins', 'raw_wins'])
def test_require_all_heights_at_each_resolution(key):
    r = example()
    assert s.durable(r, 'carry')
    r[key][-1][1] = False
    assert not s.durable(r, 'carry')
    r[key].pop()
    assert not s.durable(r, 'carry')


def test_dense_confirmation_required():
    q = [[0.]*5 for _ in range(10)]
    r = dict(example(), tapes=[0, 1], raw_tapes=[0, 1], hits=[[True, True]]*9,
             steps=[10, 10], q=[q, q], exit=[0, 0], pan=[0.]*9)
    with pytest.raises(AssertionError):
        ds.validate(r)
    r['dense'] = [[False, True, False, True] for _ in range(41)]
    assert ds.validate(r) == 200
    r['dense'][0][1] = False
    with pytest.raises(AssertionError):
        ds.validate(r)


def test_best_game_is_removed_as_a_unit():
    rows = [dict(example(), key='914-2', j=j) for j in (2, 3)]
    rows.append(dict(example(), key='914-3', j=1))
    result = s.compare(rows, 'carry', 'base')
    assert result['net'] == 3 and result['omit_best'] == 1


def test_pins():
    for module in (p, d):
        assert sha256(module.PLAN.read_bytes()).hexdigest() == module.LOCK
        if module.REPORT.exists():
            report = json.loads(module.REPORT.read_bytes())
            assert report['pins'][str(module.OUT)] == sha256(module.OUT.read_bytes()).hexdigest()
