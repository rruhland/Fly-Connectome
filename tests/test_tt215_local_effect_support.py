import numpy as np

from scripts.experimental.tt215_local_effect_support import DT, censored_impulse, match


def optical_pair(v_after=(.65, 3.20, 2.65), pad_shift=.0):
    event = 1.43
    q = np.array([.18, -1.51, 1.])
    vl = np.array([-.24, -3.76, .42])
    gr = np.array([0., 0., -9.81])
    v_after = np.asarray(v_after)
    times = event + np.r_[np.arange(-.131, -.042, 1 / 120), np.arange(.035, .126, 1 / 120)]
    xy = [(t, q + (vl if t < event else v_after) * (t - event) + .5 * gr * (t - event) ** 2)
          for t in times]
    poses = [(j * DT, q + [pad_shift, 0, 0]) for j in range(73, 103)]
    return censored_impulse(xy, poses, 1.21)


def test_two_measured_arcs_can_span_unobserved_touch():
    fit = optical_pair()
    assert .077 < fit['blind_gap_s'] < .093
    assert abs(fit['time'] - 1.43) < 1.e-10
    np.testing.assert_allclose(fit['incoming'], [-.24, -3.76, .42], atol=1.e-10)
    np.testing.assert_allclose(fit['outgoing'], [.65, 3.20, 2.65], atol=1.e-10)
    assert fit['available'] >= fit['time'] + .08


def test_no_gap_invention_when_one_ballistic_arc_or_away_from_body():
    assert optical_pair(np.array([-.24, -3.76, .42])) is None
    assert optical_pair(pad_shift=.2) is None


def test_shared_play_requires_exact_events_before_issue_and_same_ball():
    a = dict(actions=[[0.] for _ in range(20)], events=[],
             placements={'delivered': [dict(far_contact={'time': .1},
                                             near_bounce={'time': .15},
                                             near_contact={'time': .3})]})
    b = dict(a, actions=a['actions'][:12] + [[.1], *a['actions'][13:]])
    assert match(a, b) == ('matched', 12)
    assert match(a, dict(b, events=[{'time': .15}]))[0] == 'mismatched events at first difference'
    assert match(a, dict(b, actions=[[.1], *b['actions'][1:]]))[0] == 'change outside reception'
