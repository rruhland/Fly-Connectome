"""Offline response allocation must leave timing, sensing and bounds alone."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.leverage_score import Comparison
from scripts.bouncing.leverage_audit import archive, report
from scripts.continual.bounce_leverage import distribute, shares
from scripts.continual.bounce_pitch import PITCH, project
from scripts.continual.bounce_window import Window


def window():
    return Window(np.zeros(5),np.array([[-1.,1.]]*5),np.full((3,5),-.25))


def test_assign_more_correction_to_slow_axis_without_mutating_history():
    body = window()
    np.testing.assert_allclose(shares(body,"weak"),np.full(3,1/3))
    # Evidence for a stationary elbow. All other axes remain ambiguous.
    body.loss[:,1] = np.where(body.speed[:,0]==0,0.,3.)
    costs = body.export().copy()
    learned = shares(body,"weak")
    assert learned[1]>.5 and learned[0]==learned[2]
    assert shares(body,"strong")[1]<1/3
    np.testing.assert_allclose(shares(body,"fixed"),np.full(3,1/3))
    np.testing.assert_allclose(shares(body,"rotated"),np.roll(learned,1))
    np.testing.assert_array_equal(body.export(),costs)
    assert body.samples==0 and body.expected is None
    with pytest.raises(ValueError):
        shares(body,"unknown")


@pytest.mark.parametrize("sign",[-1.,1.])
def test_total_correction_in_radians_is_unchanged_across_unequal_strides(sign):
    action = sign*np.array([.2,.6,.35,.53,.1])
    original = action.copy()
    offset = sign*np.deg2rad([0.,1.,2.,3.,0.])
    stride = np.deg2rad([1.,2.,2.5,3.,1.])
    allocation = np.array([.6,.3,.1])
    assert distribute(action,offset,stride,0.,allocation) is action
    base = project(action,offset,stride,.7)
    total = ((base-action)*stride)[PITCH].sum()
    actual = distribute(action,offset,stride,.7,allocation)
    np.testing.assert_allclose(((actual-action)*stride)[PITCH],total*allocation)
    np.testing.assert_array_equal(action,original)
    np.testing.assert_array_equal(actual[[0,4]],action[[0,4]])


def test_matched_prior_and_candidate_only_change_split_after_optical_rise():
    study = Comparison("check")
    assert all(map(study.context_enabled,study.roles))
    trial = SimpleNamespace(lift_range=None,window=window(),follow=SimpleNamespace(seen=False),
                            pitch_projection=None)
    trial.window.loss[:,1] = np.where(trial.window.speed[:,0]==0,0.,3.)
    study.configure(trial,"prior")
    assert trial.pitch_projection is None
    study.configure(trial,"relative")
    args = (np.ones(5)*.5,np.zeros(5),np.full(5,.045),1.)
    baseline = project(*args)
    np.testing.assert_array_equal(trial.pitch_projection(*args),baseline)
    assert trial.pitch_projection.mean() is None
    trial.follow.seen = True
    assert trial.pitch_projection(*args)[2]<baseline[2]
    assert trial.pitch_projection.count==1


def test_archive_uses_only_observed_history_and_stops_at_missing_write():
    arm = SimpleNamespace(tangent=lambda q:np.full((3,5),-.25))
    row = dict(sampled=.1,q=[0.]*6,ref=[0.]*6,wrote=False)
    data = dict(active=.1,home=[0.]*5,limits=[[-1.,1.]]*5,
                exchanges=[dict(sampled=.05),row,dict(sampled=.2)])
    observations = archive(data,arm)
    assert observations==[dict(ms=0,measured=[0.]*3,allocation=[.333]*3)]


def test_mixed_panels_score_only_matched_roles_and_count_failed_drops():
    miss = dict(trigger=False,acquired=False,settled=False,hits=[],targets=[])
    hit = dict(active=True,rise=50,speed=.02,ms=200)
    repeat = dict(trigger=True,acquired=True,settled=True,hits=[hit,dict(hit,ms=440)],
                  targets=[[230,2,0,0,0,0]])
    def panel(change,**roles):
        return dict(transfer=change,cases=dict(drive=dict(rows=[roles])))
    results = report([panel(False,prior=miss,relative=miss,hold=miss),
                      panel(True,prior=miss,relative=repeat)])
    assert set(results)=={"prior","relative"}
    candidate = results["relative"]
    assert candidate["n"]==2 and candidate["triggered"]==1
    assert candidate["early"]==candidate["changed"]==candidate["repeat"]==1
    assert candidate["vs_prior"]["net"]==1
