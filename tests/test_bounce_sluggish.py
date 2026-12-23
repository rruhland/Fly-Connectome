"""Reproduce delayed-drive fits from public, acknowledged exchanges only."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.plate_score import Drive, DT
from scripts.bouncing.sandbox_stream import drive_profile
from scripts.bouncing.sluggish_score import Comparison, wrist_drives
from scripts.bouncing.wrist_response import fit, paths, trace
from scripts.continual.bounce_sluggish import Recall
from scripts.continual.bounce_reuse import Reuse


def test_timing_ablation_changes_only_selected_simulated_delays():
    from collections import deque
    panel = Comparison("timing")
    body = wrist_drives({20})["closest_20"]
    for role in panel.roles:
        cam = SimpleNamespace(body=body,history=deque(maxlen=12),wrist=deque(maxlen=12))
        panel.vary_world(cam,role)
        assert cam.body.fps==20
        assert cam.history.maxlen==cam.wrist.maxlen==(6 if role in ("relative","combined") else 12)
        assert cam.body.delay==pytest.approx(.024 if role in ("delivery","combined") else .039)
        assert getattr(cam,"drive_saving",0.)==(.020 if role=="drive" else 0.)
    assert body.delay==.039


def test_batched_fit_agrees_with_physical_clock_in_fake_bus():
    goals = np.array([-.2,-1.6,-3.,-4.5,-5.,-.8,0.,1.,1.,0.])
    times = np.arange(len(goals)+1)/30.
    profiles = list(wrist_drives({30}).values())
    grid = [(b.speeds[3],b.acceleration,b.lag*1000,b.slack) for b in profiles]
    result = paths(times,goals,grid)
    for i,b in enumerate(profiles):
        drive = Drive(np.zeros(5),b)
        steps = [0.]
        for k,g in enumerate(goals):
            drive.issue(times[k],[0.,0.,0.,np.deg2rad(g),0.])
            for j in range(10):
                drive.advance((10*k+j)*DT)
            steps.append(np.degrees(drive.q[3]))
        np.testing.assert_allclose(result[:,i],steps,atol=1.e-10)
    estimate = fit([(times,goals,result[:,0]),(times,goals*.01,np.zeros(len(times)))])
    assert estimate["training_indices"]==[0]
    assert estimate["predicted_mae_deg"][0]==0.
    assert estimate["near_count"]>1
    with pytest.raises(ValueError):
        fit([(times,goals*.01,result[:,0])])


def test_trace_uses_initial_error_and_terminal_read():
    def joints(w):
        return [0.,0.,0.,np.deg2rad(w),0.,0.]
    record = dict(active=.20,exchanges=[
        dict(sampled=.16,wrote=False),
        dict(sampled=.20,wrote=True,q=joints(20.5),ref=joints(20),issued=joints(18)),
        dict(sampled=.23,wrote=True,q=joints(20.4),ref=joints(18),issued=joints(16))],
        terminal_feedback=dict(sampled=.26,q=joints(19.)))
    t,u,y = trace(record)
    np.testing.assert_allclose(t,[0.,.03,.06])
    np.testing.assert_allclose(y,[0.,-.1,-1.5])
    np.testing.assert_allclose(u,[-2.,-4.])
    record["terminal_feedback"]["sampled"] = .6
    with pytest.raises(ValueError):
        trace(record)


def test_profile_is_only_a_copy_of_numeric_diagnostics():
    from scripts.bouncing.bridge import JOINTS
    settings = SimpleNamespace(output_for=lambda j:120 if j=="gripper" else 150,speed_raw=398)
    config = dict(P_Coefficient=dict.fromkeys(JOINTS,32),
                  D_Coefficient={"unavailable":"connection details"},
                  Maximum_Acceleration={"shoulder_pan":120},private={"x":4})
    session = SimpleNamespace(settings=settings,follower=SimpleNamespace(motor_configuration=config))
    result = drive_profile(session)
    config["P_Coefficient"]["shoulder_pan"] = 123
    assert result["requested_caps_raw"]==[150]*5+[120]
    assert result["connection_registers"]=={"P_Coefficient":[32]*6}


def test_reuse_is_conditional_on_observed_rise_and_response():
    follow = SimpleNamespace(seen=False,samples=[])
    window = SimpleNamespace(measured=np.zeros(3),vertical=np.ones(3))
    t = 0.
    policy = Recall(window,follow,np.zeros(3),lambda:t,"wrist")
    opening = np.array([.1,-.2,-.15,-.3,.25])
    other = np.array([.25,.15,.05,.08,-.1])
    def step(action):
        return policy(action,np.zeros(5),np.ones(5)*.04,0.)
    np.testing.assert_array_equal(step(opening),opening)
    t = .21
    np.testing.assert_array_equal(step(other),other)
    follow.seen = True
    t = .24
    np.testing.assert_allclose(step(other),[.25,.15,.05,-.3,-.1])
    policy.peak = .13
    t = .27
    np.testing.assert_array_equal(step(other),other)
    assert policy.adjusted==1


def test_only_reissue_real_opening_steps_and_only_once_ball_rises():
    follow = SimpleNamespace(seen=False,samples=[])
    window = SimpleNamespace(measured=np.zeros(3),vertical=np.ones(3),
                             speeds=np.zeros((6,1,3)),response_weights=lambda:np.ones((1,3)))
    t = 0.
    policy = Reuse(window,follow,np.zeros(3),lambda:t)
    stride = np.array([.07,.08,.09,.10,.11])
    def step(accepted,proposal):
        # Reference is the clipped, quantized target from the last exchange.
        offset = np.array([1.,*accepted,1.])*stride
        action = np.array([.2,*proposal,-.1])
        return policy(action,offset,stride,0.)
    for i,ref in enumerate(([0.,0.,0.],[0.,-.1,-.15],[0.,-.3,-.15],[0.,-.2,-.18])):
        t = i/30.
        step(ref,[-.3,-.3,-.3])
    np.testing.assert_allclose(policy.lift,[0.,-.2,-.15])
    t = .20
    base = [.1,.1,-.16]
    np.testing.assert_allclose(step([0.,0.,0.],base),[.2,*base,-.1])
    follow.seen = True
    t = .22
    # Zero net pitch isolates the nonzero response gate from face flattening.
    level = np.array([.2,.1,.1,-.17,-.1])
    np.testing.assert_allclose(policy(level,np.zeros(5),stride,.1),level)
    t = .23
    np.testing.assert_allclose(step([0.,0.,0.],base),[.2,.1,-.2,-.16,-.1])
    # A partial measured rise halves the adjustment. A stronger learner
    # request stays intact, as do all axes without an opening lift.
    policy.peak = .09
    t = .26
    np.testing.assert_allclose(step([0.,-.2,-.16],base),[.2,.1,-.05,-.16,-.1])
    policy.cross = .27
    t = .30
    np.testing.assert_allclose(step([0.,-.25,-.32],base),[.2,*base,-.1])
    policy.cross = None
    t = .45
    np.testing.assert_allclose(step([0.,-.1,-.4],base),[.2,*base,-.1])
    assert policy.reused==[230,260]
