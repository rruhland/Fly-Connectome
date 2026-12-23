"""Offline pending lift checks. Commands are normalized increments."""
import numpy as np
import pytest

from scripts.continual.bounce_headroom import allowance, restrict, unload
from scripts.continual.bounce_window import Window


def bank():
    return Window(np.zeros(5),np.array([[-1.,1.]]*5),np.full((3,5),-.2))


def test_unfinished_lift_uses_measured_motion_from_loaded_pose():
    w = bank()
    q = np.deg2rad([0.,.5,1.,0.,0.])
    home = np.zeros(5)
    stride = np.deg2rad([2.,1.,2.,1.,3.])
    action = np.array([.2,-1.,-.75,.4,-.13])
    with pytest.raises(ValueError):
        restrict(w,home,action,stride,"one")
    w.observe(q,home)
    out = restrict(w,home,action,stride,"one")
    np.testing.assert_allclose(out,[.2,-1.,-.50,.4,-.13])
    target = np.deg2rad([0.,-.97,-.97,.35,0.])
    w.acknowledge(target)
    w.observe(q+np.deg2rad([0.,.13,-.5,0.,0.]),target)
    out = restrict(w,target,action,stride,"one")
    np.testing.assert_allclose(out,[.2,0.,-.265,.4,-.13])
    np.testing.assert_allclose(action,[.2,-1.,-.75,.4,-.13])
    assert w.samples==2
    np.testing.assert_array_equal(w.expected,target)


def test_proposal_never_changes_downward_targets_or_reverses_lift():
    w = bank()
    rng = np.random.default_rng(24)
    ref = np.zeros(5)
    stride = np.full(5,.04)
    for _ in range(40):
        w.observe(rng.normal(0.,.02,5),ref)
        action = rng.uniform(-.75,.75,5)
        out = restrict(w,ref,action,stride)
        assert np.all(out>=action) and np.all(out<=np.maximum(action,0.))
        np.testing.assert_array_equal(out[[0,4]],action[[0,4]])
        ref = np.round(ref+out*stride,3)
        w.acknowledge(ref)


def test_drives_change_their_own_allowance():
    w = bank()
    w.loss[:,0] = np.where(w.speed[:,0]>12,5.,0.)
    w.loss[:,1] = np.where(w.speed[:,0]>12,0.,5.)
    assert allowance(w)[0]<allowance(w)[2]<allowance(w)[1]
    assert allowance(w,"opposite")[0]>allowance(w,"opposite")[1]
    np.testing.assert_allclose(allowance(w,"swap"),np.roll(allowance(w),1))
    with pytest.raises(ValueError):
        allowance(w,"unknown")


@pytest.mark.parametrize("rule",["balance","home","pending","learned","partial"])
def test_unload_only_spends_existing_lift_inside_ordinary_limits(rule):
    w = bank()
    home = np.zeros(5)
    w.observe(home,home)
    target = np.deg2rad([0.,-6.,-.3,.2,0.])
    w.acknowledge(target)
    w.observe(.3*target,target)
    action = np.array([.1,-.4,-.5,-.3,-.2])
    stride = np.deg2rad([2.,3.,1.,3.,2.])
    result = unload(w,target,action,stride,rule)
    np.testing.assert_array_equal(result[[0,3,4]],action[[0,3,4]])
    displacement = np.degrees(result*stride)
    assert 0.<displacement[1]<=1.75000001
    assert 0.<=displacement[2]<=.300001
    assert np.max(abs(result))<=.8
    np.testing.assert_array_equal(w.expected,target)
    lowering = np.full(5,.4)
    assert np.all(unload(w,target,lowering,stride,rule)>=lowering)


def test_post_rise_changes_two_decisions_only():
    from types import SimpleNamespace
    from scripts.bouncing.headroom_score import Comparison
    trial = SimpleNamespace(lift_range=True,follow=SimpleNamespace(seen=False),
                            use_window=lambda _: None,window=bank(),active=None,
                            stride=np.full(5,.05),choose=lambda q,ref:-np.ones(5)*.1)
    Comparison("check").configure(trial,"relative")
    q = np.zeros(5)
    ref = np.deg2rad([0.,-3.,-2.,-1.,0.])
    trial.window.observe(q,q)
    assert trial.choose(q,ref)[2]<0.
    trial.active = 1.
    assert trial.choose(q,ref)[2]<0.
    trial.follow.seen = True
    assert trial.choose(q,ref)[2]>0.
    assert trial.choose(q,ref)[2]>0.
    assert trial.choose(q,ref)[2]<0.


def test_feedback_audit_includes_last_read_only_sample():
    from scripts.bouncing.headroom_audit import archive, feedback
    rows = [dict(sampled=i/30,q=[0.]*6,ref=[0.]*6,issued=[0.,0.,-.1,0.,0.,0.])
            for i in range(5)]
    result = archive(dict(active=0.,exchanges=rows,terminal_feedback=dict(sampled=5/30,q=[0.]*6)))
    assert result["flat_feedback_ms"][2]==167
    panel = dict(transfer=False,cases=dict(wrist=dict(rows=[dict(relative=dict(motion=result))])))
    assert feedback([panel])==dict(zero=dict(observed=2,requested=1,flat=1),
                                   moving=dict(observed=1,requested=0,flat=0))
