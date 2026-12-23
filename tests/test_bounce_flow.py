from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_flow import Flow


def fixture():
    flow = Flow()
    learner = SimpleNamespace(last=np.array([-.1,-.1,-.5,-.2,-.1]),current_valid=np.ones(5,bool))
    player = SimpleNamespace(deadline=3,tick=7)
    def read(q):
        assert player.deadline==player.tick
        return np.array([-.06,-.05,-.04,-.09,-.08])
    player.read = read
    def point(stamp,z):
        return dict(stamp=stamp,sampled=stamp+.01,point=[0.,0.,1.+z])
    args = dict(action=np.zeros(5),player=player,learner=learner,q=np.zeros(5),
                samples=[point(.95,.18),point(1.,.11)],center=[0.,0.,1.],
                now=1.033,active=1.,vertical=-np.ones(3))
    return flow,args


def test_one_inverse_read_preserves_time_and_previous_issued_bounds():
    flow,args = fixture()
    original = args["learner"].last.copy()
    out = flow.apply(**args)
    np.testing.assert_allclose(out*2.5,[0.,-.1,-.2,-.2,0.])
    np.testing.assert_array_equal(args["learner"].last,original)
    assert args["player"].deadline==3 and flow.used==[33]
    args["player"].tick += 2
    assert flow.apply(**args) is args["action"]


@pytest.mark.parametrize("case",["before","opening","active","moving","late","blank","rise",
                                 "plane","stale","future","lost","inactive"])
def test_no_flow_without_elapsed_deadline_acknowledged_lift_and_descent(case):
    flow,args = fixture()
    if case=="before":
        args["active"] = None
    if case=="opening":
        args["active"] = args["now"]
    if case=="active":
        args["player"].tick = 5
    if case=="moving":
        args["action"][0] = -.01
    if case=="late":
        args["player"].tick = 9
    if case=="blank":
        args["samples"][-1]["point"] = None
    if case=="rise":
        args["samples"][-1]["point"][2] = 1.22
    if case=="plane":
        args["samples"][-1]["point"][2] = 1.
    if case=="stale":
        args["now"] = 1.09
    if case=="future":
        args["samples"][-1]["sampled"] = 1.05
    if case=="lost":
        args["learner"].last[:] = 0.
    if case=="inactive":
        args["player"].deadline = None
    assert flow.apply(**args) is args["action"] and not flow.used


def test_filter_invalid_and_lowering_axes_and_never_invent_lift():
    flow,args = fixture()
    args["learner"].current_valid[1] = False
    args["vertical"][1] = .4
    args["player"].read = lambda q: np.array([-.1,-.1,-.1,.2,-.1])
    assert flow.apply(**args) is args["action"]
    args["player"].read = lambda q: np.array([-.1,-.1,-.1,-.02,-.1])
    np.testing.assert_allclose(flow.apply(**args),[0.,0.,0.,-.04,0.])


def test_restore_deadline_after_failed_read():
    flow,args = fixture()
    def fail(q):
        raise RuntimeError("read failed")
    args["player"].read = fail
    with pytest.raises(RuntimeError,match="read failed"):
        flow.apply(**args)
    assert args["player"].deadline==3 and not flow.used


def test_reversal_audit_uses_measured_clock_and_preserves_input():
    from scripts.bouncing.flow_audit import brake,cadence
    step = np.array([[-.44,-.44,-1.76],[-.62,-1.05,0.],[-.62,-1.05,-.88],
                     [1.32,1.76,1.76],[0.,0.,0.],[0.,0.,0.]])
    original = step.copy()
    trace = np.pad(step,((0,0),(1,1)))
    assert cadence(trace)["repeats"]==2
    assert cadence(trace)["max_pitch_step_change_deg"]==pytest.approx(2.81)
    measured = np.vstack((np.zeros((2,3)),np.cumsum(step[:-2],axis=0)))
    report = brake(step,measured,-np.ones(3),3)
    assert report["trim_last_lift"]["max_step_change_deg"]<report["observed_goals"]["max_step_change_deg"]
    np.testing.assert_array_equal(step,original)
