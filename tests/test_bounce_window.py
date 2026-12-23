"""Check the physical-input estimates and separation from the real actuator."""
import numpy as np
import pytest

from scripts.bouncing.window_audit import archive, curve, report, timing
from scripts.bouncing.plate_score import BODIES
from scripts.continual.bounce_fall import approach
from scripts.continual.bounce_window import Window
from scripts.continual.bounce_follow import Follow


def window(prior=None,room=(1.,1.,1.)):
    home = np.zeros(5)
    limits = np.array([[-1.,1.]]*5)
    limits[1:4,0] = -np.array(room)
    return Window(home,limits,np.full((3,5),-.2),prior)


def test_projection_never_issues_a_target_or_consumes_a_sample():
    model = window(room=(0.,.01,.5))
    np.testing.assert_allclose(model.probe,[0.,-.01,-np.deg2rad(1.5)])
    assert model.samples==0 and model.expected is model.measured is None
    ref = np.zeros(5)
    model.observe(ref,ref)
    fixed = model.curve("fixed")
    np.testing.assert_allclose(model.curve(),fixed)
    assert 0.<model.lead()<=8.
    assert not model.q.any() and not model.velocity.any() and not model.queue.any()
    assert model.expected is None
    assert not ref.any()
    model.acknowledge(ref)
    assert not model.queue.any()
    with pytest.raises(ValueError):
        model.curve("made-up")


def test_retained_slow_response_moves_lead_later_and_new_pose_forgets():
    base = window()
    slow = (base.delay==7)&(base.speed==12)&(base.accel==180)
    cost = np.broadcast_to(np.where(slow,0.,1.6),base.loss.shape)
    learned = window(cost)
    assert learned.peak()>base.peak()
    assert learned.lead()==8.
    assert window(room=(0.,0.,0.)).lead()==4.
    np.testing.assert_allclose(learned.curve("local"),base.curve())
    assert not learned.velocity.any() and learned.expected is None


def test_estimated_lead_cannot_advance_first_flight():
    packets = []
    class Player:
        update = packets.append
    player = Player()
    samples = [dict(stamp=0.,point=[0.,0.,.20]),dict(stamp=.04,point=[0.,0.,.15])]
    follow = Follow(player,samples,4.)
    follow.ticks = window().lead()
    player.update((30.,None,None))
    assert packets[0][0]==30.
    samples.append(dict(stamp=.08,point=[0.,0.,.18]))
    player.update((45.,None,None))
    assert packets[1][0]==45.-follow.ticks


def test_evaluator_accounts_for_stuck_or_delayed_axes():
    step = -np.deg2rad(np.full(3,1.5))
    slow = curve(BODIES["slow"],step,np.array([-.2,-.2,0.]))
    assert not slow.any()
    bright = curve(BODIES["bright"],step,np.full(3,-.2))
    assert not bright[:7].any() and max(bright)>.01


def test_fall_uses_available_frames_and_preserves_missing_values():
    center = [0.,0.,.15]
    def frame(t):
        return dict(stamp=t,sampled=t+.01,point=[0.,0.,.35-4.905*max(t,0.)**2])
    frames = [frame(i*.04) for i in range(-4,3)]
    t = .1
    mark = approach(frames,center,t)
    assert mark==dict(height_mm=169,age_ms=20,pair_ms=102,fall_ms=102,period_ms=40)
    future = dict(frame(.095),sampled=.11)
    assert approach(frames+[future],center,t)==mark
    assert approach(frames+[dict(future,sampled=t,point=None)],center,t) is None
    assert approach(frames[:-3],center,t) is None
    assert approach(frames,center,None) is None
    assert approach(frames[-1:],center,t)["fall_ms"] is None
    data = dict(active=t,samples=frames,center=center,
                exchanges=[dict(sampled=t,q=[0.]*6),dict(sampled=t+.033,q=[.1]*6)])
    assert archive(data)==dict(approach=mark,first_change_ms=33,observed_ms=33)


def test_ui_distinguishes_host_frame_age_from_response():
    from scripts.bouncing.console import motion_text
    report = dict(estimated_lift_mm=1.,span_ms=200,estimated_up_mm_s=30,
                  travel_deg=[0.]*5,target_deg=[0.]*5,response_ms=[None,None,100,67,None],
                  start_mark=dict(height_mm=65,age_ms=12),peak_axes_mm_s=[0,0,10,20,0])
    _,body = motion_text(report)
    assert "Host age 12 ms" in body and "65 mm" in body and "100 ms" in body
    assert len(body.splitlines())==3 and "peak" in body


def test_window_audit_separates_missing_detection_from_late_activation():
    model = window()
    row = dict(probe=model.probe,vertical=model.vertical,at=None,
               predictions=dict(fixed=model.curve("fixed")),hits=[dict(ms=200,speed=0.)],
               approach=dict(pair_ms=11,fall_ms=None),arrivals=[])
    body = BODIES["bright"]
    missing = timing(row,body)
    late = timing(dict(row,at=205),body)
    result = report([[[missing,late]]])
    assert result["all"]["n"]==2
    assert result["observed"]==result["after_impact"]==result["neither"]==1
    assert result["projections"]=={"pair_ms":dict(n=1,mae_ms=16.,bias_ms=16.)}
