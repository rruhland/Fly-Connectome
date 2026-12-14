from types import SimpleNamespace

import numpy as np

from scripts.continual import velocity_feedback as v


def fixture():
    return SimpleNamespace(last=(.10,), t=3, request=(0., -.1), stride=np.ones(5)*.08,
        lo=np.ones(5)*-1., hi=np.ones(5), inverse=np.eye(5), lever=1., start=np.zeros(5),
        arm=SimpleNamespace(tangent=lambda q: np.eye(5)))


def test_ramp_replaces_only_requested_vertical_increment_then_releases():
    m = v.Velocity('ramp', None)
    b = fixture()
    q = np.zeros(5)
    raw = np.r_[np.full(5,.1),0.]
    expected = raw.copy()
    expected[2] = -.1/60/.08
    np.testing.assert_allclose(m.command(b, q, q, raw), expected)
    b.t = 8
    assert m.command(b, q, q, raw) is raw


def test_previous_transition_only_updates_local_model_and_respects_limits():
    prior = v.Response()
    m = v.Velocity('carry', prior)
    q = np.zeros(5)
    b = fixture()
    for j in range(3):
        x = m.command(b, q+j*.001, q+j*.004, np.zeros(6))
        assert x[-1] == 0 and abs(x).max() <= .35
    assert prior.count == 0 and m.model.count == 2
    assert not np.array_equal(m.model.weights, prior.weights)
    assert max(abs(row['correction']) for row in m.log) <= .1


def test_first_rise_gate_and_complete_comparisons():
    d = v.report()
    assert d == v.screen.read(v.ROOT/'results.json')
    assert d['advance']['ramp'] and not d['adaptive']
    assert all(max(r['first_change_vs_carry'].values()) < r['first_contact'] for r in d['rows'].values())
    assert not v.better([1., 2., None], [9., 9., 9.], .8, 2)
