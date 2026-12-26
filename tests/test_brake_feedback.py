import numpy as np

from scripts.continual.brake_feedback import correct,Credit,STEP,LEVER


def test_no_deferred_correction_for_blocked_motion_or_roundoff():
    g = -.5*np.ones(3)
    hi = np.ones(3)
    np.testing.assert_array_equal(correct(4,g,np.zeros(3),hi),np.zeros(3))
    np.testing.assert_array_equal(correct(3,g,-hi,hi),-hi)
    np.testing.assert_array_equal(correct(-STEP*abs(LEVER).sum(),g,-hi,hi),np.zeros(3))
    np.testing.assert_array_equal(correct(-STEP*abs(LEVER).sum(),g,-hi,hi,raw=True),hi)


def test_feedback_uses_only_already_observed_intervals():
    learner = Credit()
    learner.begin()
    for i in range(3):
        learner.observe(np.ones(3)*i)
        edits,info = learner.decide(-np.ones(3),np.ones(3))
        assert (info is not None)==(i==2)
        if i<2:
            assert not edits.any()
        learner.accept(np.ones(3))
    learner.begin()
    assert learner.pending is None and not learner.errors
