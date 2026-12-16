import numpy as np
from scripts.continual import separate_surprises as study,separate_score,active_attribution_score


def test_transient_does_not_use_future_packets():
    start = [.27,.04,1.06,-.98,-3.78,-.51]
    early = [.22,-.12,1.02,-1.41,-4.82,-1.23]
    estimate = study.transient([start,None,early])
    assert estimate[2]<-.05
    np.testing.assert_array_equal(study.transient([start,None,early,None,[10.]*6]),estimate)
    np.testing.assert_array_equal(study.transient([start,None]),np.zeros(6))
    np.testing.assert_array_equal(study.transient([start,None,None]),np.zeros(6))


def test_precontact_correction_leaves_late_changes_unchanged():
    start = [0.,0.,.79,0.,-3.,-3.]
    second = [.05,-.1,.83,0.,-2.6,1.]
    np.testing.assert_array_equal(study.transient([start,None,second]),np.zeros(6))


def test_openings_and_surface_controls():
    assert separate_score.report()==study._read(study.ROOT/'results.json')


def test_independent_native_games():
    assert active_attribution_score.report()==study._read(active_attribution_score.ROOT/'results.json')
