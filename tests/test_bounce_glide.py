from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.glide_audit import metrics
from scripts.continual.bounce_glide import Glide
from scripts.continual.bounce_measured import FeedbackPitch


Z = np.zeros(3)
VERTICAL = np.array([-.22,-.33,-.24])


def descent():
    samples = [dict(stamp=t,sampled=t+.010,point=[0.,0.,h])
               for t,h in [(.94,.16),(.99,.12)]]
    marks = [([200,350],[200,y,14],None) for y in (228,258)]
    return samples,marks


def test_first_step_unchanged_then_taper_once_from_actual_reference():
    d = Glide()
    samples,marks = descent()
    first = np.radians([0.,-.4,-3.])
    np.testing.assert_array_equal(d.shape(first,Z,VERTICAL,samples,marks,55.,1.,1.),first)
    d.apply(first,Z,Z,VERTICAL)
    acknowledged = np.radians([0.,-.36,-2.99])
    follow = d.shape(Z,acknowledged,VERTICAL,samples,marks,55.,1.033,1.)
    np.testing.assert_allclose(np.degrees(follow),[0.,-.18,-.68])
    np.testing.assert_array_equal(d.shape(Z,acknowledged,VERTICAL,samples,marks,55.,1.04,1.),Z)
    assert d.extensions==[1.033]


@pytest.mark.parametrize("case",["noise","late","same","outside","blank","future","hand","held","no_lift"])
def test_no_continuation_without_a_valid_observed_approach(case):
    d = Glide()
    samples,marks = descent()
    offset = np.radians([0.,-.44,-1.75])
    d.previous = Z
    now = 1.033
    if case=="noise":
        marks[0][1][1] = 256
    elif case=="late":
        now = 1.085
    elif case=="same":
        samples[0]["stamp"] = samples[1]["stamp"]
    elif case=="outside":
        marks[1][1][0] = 300
    elif case=="blank":
        marks[1] = None,marks[1][1],None
    elif case=="future":
        samples[-1]["sampled"] = 1.04
    elif case=="hand":
        marks[1][0][1] += 30
    elif case=="held":
        samples[-1]["sampled"] = .995
    elif case=="no_lift":
        d.previous = offset.copy()
    np.testing.assert_array_equal(d.shape(Z,offset,VERTICAL,samples,marks,55.,now,1.),Z)
    assert not d.extensions


def test_soften_only_the_reversing_joint_and_respect_pending_budget():
    d = Glide()
    d.previous = Z
    step = np.radians([.21,.68,-.9])
    offset = np.radians([-.09,-.97,-.53])
    out = d.shape(step,offset,VERTICAL,[],[],55.,1.3,1.)
    np.testing.assert_allclose(np.degrees(out),[.21,.34,-.9])
    assert d.reversals==[1.3]
    beyond = np.full(3,-.04)
    np.testing.assert_array_equal(d.apply(-np.ones(3)*.006,beyond,Z,VERTICAL),Z)


@pytest.mark.parametrize("large",[False,True])
def test_shallow_recovery_uses_rise_once_and_preserves_lifting_axes(large):
    samples,marks = descent()
    samples[0].update(point=[0.,0.,.008])
    samples[1].update(point=[0.,0.,.100 if large else .034])
    marks[0][1][1] = 328
    marks[1][1][1] = 260 if large else 310
    d = FeedbackPitch(object(),SimpleNamespace(samples=samples),
                      np.zeros(3),lambda:1.,marks)
    d.start = .9
    d.short_rise = True
    action = np.array([.2,0.,-.2,0.,.12])
    args = action,np.radians([0.,-1.,-.5,-2.,0.]),np.radians([4.]*5),0.
    first = d(*args)
    second = d(*args)
    np.testing.assert_allclose(first[[0,4]],action[[0,4]])
    if large:
        np.testing.assert_array_equal(first,second)
        assert first[2]>0.
    else:
        assert first[2]==action[2] and 0.<first[3]<.1
        np.testing.assert_array_equal(second,action)


def test_motion_summary_counts_pitch_reversals_and_separates_stationary_steps():
    steps = np.zeros((5,5))
    steps[0] = [1.,.3,-.3,-2.,0.]
    steps[1] = [-1.,-.3,.3,-.7,0.]
    result = metrics(steps,VERTICAL)
    assert result["reversals"]==2 and result["flat_start"]==3
    assert result["goal_67_mm"]==result["peak_mm"]
