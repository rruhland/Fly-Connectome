import numpy as np

from scripts.experimental import tt525_margin_choice as field
from scripts.experimental import tt525_optical_margin as optics


def test_hidden_truth_or_no_visible_floor_never_becomes_a_numeric_miss():
    options = dict(grade='floor', trajectory_count=0, actual_legal=False, signed_landing_slack=None)
    assert field.interval(options) is None
    assert field.interval(dict(options, grade='own_half', trajectory_count=0)) is None
    assert field.interval(dict(options, grade='own_half', trajectory_count=7)) == (-.70, 0., 'fault_interval')
    assert field.interval(dict(options, actual_legal=True)) == (0., .64, 'legal_interval')


def test_terminal_geometry_sign_constraint_difference_is_not_a_point_label():
    unknown_long = field.interval(dict(grade='long_past_endline', trajectory_count=8, actual_legal=False))
    actual_score = field.interval(dict(signed_landing_slack=.12))
    lo, hi, tag = field.delta(unknown_long, actual_score)
    assert np.allclose([lo, hi], [.12, .82])
    assert tag == 'censored_pair'
    assert field.delta(None, actual_score) is None


def test_table_bounds_hold_geometric_signed_landing_convention():
    assert min(optics.bounds([0., .3, .75])) == .3
    assert min(optics.bounds([0., -.14, .75])) == -.14
    assert np.isclose(min(optics.bounds([0., 1.52, .75])), -.15)
    assert np.isclose(min(optics.bounds([-.82, .4, .75])), -.0575)


def test_referee_timing_uses_only_own_award_after_a_real_incoming():
    events = [{'kind':'legal_return','side':1,'time':.1,'ball':None},
              {'kind':'legal_return','side':-1,'time':.4,'ball':None},
              {'kind':'contact','side':1,'time':.7,'ball':None},
              {'kind':'legal_return','side':1,'time':.9,'ball':None},
              {'kind':'point','winner':1,'time':2.,'reason':'out','ball':None}]
    assert optics.first_public_settlement(events,0,25)==('legal',54.)
    assert optics.first_public_settlement(events,1,25)==('unresolved',None)
