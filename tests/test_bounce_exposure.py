"""Integrated table exposures, measured marks and propagation. Offline only."""
import cv2
import numpy as np
import pytest

from scripts.bouncing.exposure_score import Exposure, expose
from scripts.bouncing.plate_score import BODIES
from scripts.bouncing.ready_views import LightTrack, Streak
from scripts.continual.bounce_exposure import ExposureClock
from scripts.continual.bounce_time import Clock


def test_observed_streak_beats_a_remote_orange_spot_then_expires():
    first = np.zeros((480,640,3),np.uint8)
    cv2.circle(first,(320,145),21,(27,132,240),-1)
    second = np.zeros_like(first)
    # Saturation is below both round-ball thresholds. This ellipse has
    # insufficient elongation for the original long streak fallback.
    cv2.ellipse(second,(323,200),(21,25),0,0,360,(87,129,181),-1)
    cv2.circle(second,(485,356),11,(34,124,218),-1)
    basic,local = LightTrack(),Streak()
    for tracker in basic,local:
        np.testing.assert_allclose(tracker.locate(1.,first)[:2],[320,145],atol=1.)
    assert basic.locate(1.04,second)[0]>450
    np.testing.assert_allclose(local.locate(1.04,second)[:2],[323,200],atol=1.)
    assert local.locate(1.08,np.zeros_like(first)) is None
    assert local.locate(1.12,second)[0]>450
    assert Streak().locate(1.,second)[0]>450


def test_local_search_does_not_lock_onto_small_background_spot():
    frame = np.zeros((480,640,3),np.uint8)
    cv2.circle(frame,(176,301),11,(25,141,228),-1)
    track = Streak()
    track.locate(1.,frame)
    cv2.circle(frame,(370,120),23,(25,135,220),-1)
    assert track.locate(1.05,frame)[0]>350


def test_shutter_integrates_only_its_path_and_clips_borders():
    frame = np.zeros((60,60,3),np.uint8)
    expose(frame,[[-1,10],[5,30]],4,np.array([64.,128.,244.]))
    assert frame[10,0].tolist()==frame[30,5].tolist()==[32,64,122]
    assert not frame[20].any() and not frame[:,-1].any()
    before = frame.copy()
    expose(frame,[[100,40]],4,np.array([64.,128.,244.]))
    np.testing.assert_array_equal(before,frame)


def test_optical_delay_only_projects_recent_descents():
    corrected,old = ExposureClock(),Clock()
    for tracker in corrected,old:
        tracker.capture(1.,[0,0,.21])
        tracker.capture(1.04,[0,0,.19])
    np.testing.assert_allclose(corrected.read(1.05,True),old.read(1.068,True))
    np.testing.assert_allclose(corrected.read(1.05,False),[0,0,.19])
    np.testing.assert_allclose(corrected.read(1.12,True),old.read(1.129,True))
    assert corrected.read(1.131,True) is None
    assert corrected.read(1.02,True) is None
    for t,z in [(1.08,.21),(1.12,.21),(1.20,.19)]:
        for tracker in corrected,old:
            tracker.capture(t,[0,0,z])
        np.testing.assert_allclose(corrected.read(t+.01,True),old.read(t+.01,True))
    corrected.capture(1.23,None)
    assert corrected.read(1.24,True) is None
    with pytest.raises(ValueError):
        ExposureClock(np.nan)


def test_coupled_table_marks_come_only_from_pixels_and_respect_availability():
    from types import SimpleNamespace
    cam = Exposure(BODIES["bright"],np.random.default_rng(83),wrist_blur=True)
    assert cam.reference is not None
    cam.tracker.locate = lambda stamp,image:None
    world = SimpleNamespace(ball=np.array([0.,0.,.2]),blade=np.zeros(3),v=np.zeros(3),events=[])
    for i in range(40):
        cam.capture(i/300,world)
    assert cam.stats["held"]>=2
    assert all(r["ball"] is None for r in cam.rows["table"])
    stamp = cam.rows["table"][0]["stamp"]
    assert not cam.feed(0.)(stamp+.008)["table"]
    assert len(cam.feed(0.)(stamp+.010)["table"])==1
