import cv2
import numpy as np
import pytest

from scripts.bouncing.ready_views import OrangeTrack, orange_ball
from scripts.continual.bounce_anchor import DropCue, WarmFlight


def test_orange_profile_ignores_white_screen_glare_and_red_blade():
    image = np.zeros((480,640,3),np.uint8)
    cv2.circle(image,(550,124),20,(255,255,255),-1)
    cv2.ellipse(image,(445,351),(96,29),4,0,360,(26,32,180),-1)
    cv2.circle(image,(130,140),7,(0,145,250),-1)
    assert orange_ball(image) is None
    cv2.circle(image,(445,310),23,(0,145,250),-1)
    np.testing.assert_allclose(orange_ball(image),(445,310,23),atol=1.)


def test_orange_profile_allows_motion_blur_and_rejects_clipped_contours():
    image = np.zeros((480,640,3),np.uint8)
    cv2.circle(image,(630,325),38,(0,128,240),-1)
    assert orange_ball(image) is None
    cv2.ellipse(image,(320,240),(20,31),30,0,360,(0,135,243),-1)
    np.testing.assert_allclose(orange_ball(image),(320,240,np.sqrt(20*31)),atol=1.)


def test_optical_warmup_preserves_command_clock():
    calls = []
    class Flight:
        def update(self,t,x,plane):
            calls.append((t,x))
            return t+6,0,0
    flight = WarmFlight(Flight(),[1,2])
    assert flight.update(3,3,0)==(9,0,0)
    assert flight.update(4,None,0) is None
    assert flight.update(5,4,0)==(11,0,0)
    assert calls==[(3,1),(5,2),(7,3),(9,4)]


def test_streak_requires_a_recent_circle_and_keeps_its_radius():
    tracker = OrangeTrack()
    image = np.zeros((480,640,3),np.uint8)
    cv2.ellipse(image,(455,205),(18,51),0,0,360,(100,160,225),-1)
    assert tracker.locate(1.,image) is None
    held = np.zeros_like(image)
    cv2.circle(held,(451,133),22,(0,135,243),-1)
    assert tracker.locate(1.1,held) is not None
    np.testing.assert_allclose(tracker.locate(1.16,image),(455,205,22),atol=1.)
    assert tracker.locate(1.27,image) is None


def test_fast_cue_bridges_one_missed_frame_after_stable_stereo():
    cue = DropCue(np.zeros(3))
    held = np.array([0.,.026,.157])
    assert cue.observe(.01,[456,133,21],held) is None
    assert cue.observe(.07,[454,134,21],held) is None
    assert cue.observe(.13,None,None) is None
    point = cue.observe(.214,[448,194,27],None)
    np.testing.assert_allclose(point,[0.,.026,.157-60*.020/21])


def test_fast_cue_rejects_slow_motion_and_unconfirmed_or_old_starts():
    for stereo,stamp,y in [(None,.10,165),(np.array([0.,0.,.2]),.12,143),
                           (np.array([0.,0.,.2]),.29,195)]:
        cue = DropCue(np.zeros(3))
        cue.observe(.01,[456,133,21],stereo)
        cue.observe(.06,[456,133,21],stereo)
        assert cue.observe(stamp,[456,y,21],None) is None


def test_fast_exposure_must_match_on_both_feeds():
    from scripts.bouncing.practice import check
    data = {k:[dict(mode="auto",fast=True,stamp=1.)] for k in ("table","arm")}
    check(data,1.04,fast=True)
    with pytest.raises(ValueError):
        check(data,1.04)
    data["arm"][0]["fast"] = False
    with pytest.raises(ValueError):
        check(data,1.04,fast=True)


def test_no_repeat_writes_before_release():
    from scripts.bouncing.sandbox_demo import fake, SANDBOX
    from scripts.bouncing.sandbox_stream import Session,IdleGap
    from scripts.bouncing.encounter import Observer
    if not (SANDBOX/"tests/bridge_fake.py").exists():
        pytest.skip("Requires the sibling Sandbox fixture")
    f,c,s = fake()
    now = [0.]
    session = Session(f,c,s,clock=lambda:now[0],idle_readback=True)
    motor = Observer(np.full(5,.08))
    motor.active = None
    def cycle():
        return session.cycle(motor,lambda q,ref:np.zeros(5),deadline=now[0]+.05)
    idle = cycle()
    assert not idle["wrote"] and "output_caps_raw" not in idle
    now[0] = .033
    motor.active = now[0]
    f.bus.values["Torque_Limit"]["elbow_flex"] = 110
    first = cycle()
    assert first["wrote"]
    assert first["output_caps_raw"]==[110]*5+[150]
    assert f.bus.values["Torque_Limit"]["wrist_flex"]==110
    f.applied_output_caps["wrist_flex"] = 140
    assert first["output_caps_raw"][3]==110
    motor.active = None
    now[0] = .123
    with pytest.raises(IdleGap):
        cycle()
    assert session.stopped
