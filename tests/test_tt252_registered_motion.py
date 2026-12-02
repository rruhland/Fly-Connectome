import numpy as np
import pytest

pytest.importorskip('mujoco')

from scripts.experimental import tt252_registered_motion as reg


def miniature(min_ticks=3.):
    a = reg.RegisteredPlayer.__new__(reg.RegisteredPlayer)
    a.forecast_tick = a.pending = None
    a.refused = {}
    a.source_forecasts = [np.array([.42, .03, 1.14, .05, -2.3, .30, .8, .1])]
    a.physical_q = np.zeros((1, 6))
    a.source = [dict(tick=50,ref=[0.]*6)]
    a.lesson = dict(hit=70.)
    a.min_remaining = np.array([min_ticks])
    return a, a.source_forecasts[0].copy(), np.zeros(6)


def test_waits_for_two_distinct_public_exposures_and_matches_body():
    a, f, q = miniature()
    assert a.register(12,f,q,q,12) is None
    assert a.register(13,f,q,q,12) is None
    candidate = a.register(14,f,q,q,14)
    assert candidate is not None and candidate[1] == 0 and candidate[-1]==34
    fallen, f, q = miniature()
    assert fallen.register(12,f,q+.19,q,12) is None
    assert fallen.pending is None


def test_declines_when_slew_lower_bound_exceeds_arrival_budget():
    a, f, q = miniature(min_ticks=23.)
    assert a.register(12,f,q,q,12) is None
    assert a.register(14,f,q,q,14) is None
    assert a.refused['no_shape_clock_body_agreement']==2
    f[2] = .23  # The early actual TT252 raw ball fit briefly predicts this false height.
    assert not reg.valid(f)
    assert a.register(16,f,q,q,16) is None
    assert a.refused['no_shape_clock_body_agreement']==2


def test_only_a_real_reward_enters_the_registered_motion_archive():
    with pytest.raises(ValueError,match='Only real legal paid'):
        reg.template(dict(near_touch_s=3.0,actual_score={'learner':0}))
