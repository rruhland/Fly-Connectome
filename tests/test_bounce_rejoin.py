"""Offline recovery, exposure and post-hold comparison checks."""
import cv2
import numpy as np
import pytest

from scripts.bouncing.exposure_score import expose
from scripts.bouncing.profile_comparison import ProfileComparison
from scripts.continual.bounce_rejoin import Rejoin
from scripts.continual.bounce_scene import IDENTITY
from scripts.continual.bounce_smear import Smear, fingers

BLADE = [390,380,76]


def render(shift):
    image = np.full((480,640,3),140,np.uint8)
    texture = np.random.default_rng(108).integers(15,190,(65,81),dtype=np.uint8)
    image[85:150,350:431] = texture[:,:,None]
    centers = [[390,160+y] for y in range(2*shift+1)]
    expose(image,centers,20,np.array([22.,122.,230.]))
    return image


def profiles(shift,wrist=True):
    detector = Smear(BLADE,[],"check",enabled=False)
    still = render(0)
    for i in range(12):
        t = i/20
        down = shift if i==11 else 0
        frame = render(down) if down else still
        detector.frame = t,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),IDENTITY
        detector.color = frame
        detector.wrist_color = frame if wrist else None
        detector.timing.append([t,t])
        mark = [390,160+down,20]
        detector.observe(t,mark,mark,BLADE[:2])
    return detector


def test_both_exposures_needed_for_early_release():
    assert profiles(7).cue=="smear"
    assert not profiles(7,wrist=False).released


def test_post_hold_uses_frame_times_and_drops_incomplete_windows():
    audit = ProfileComparison(BLADE,False)
    for i,down in enumerate([0]*11+[7,28]):
        t = i/20
        image = render(down)
        mark = [390,160+down,20]
        frame = t,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),IDENTITY
        audit.append(frame,image,image,[t,t],BLADE[:2],(mark,mark),True if i>6 else None)
    result = audit.finish(True)
    assert result["cue"]=="smear" and result["early_ms"]==50.
    assert result["candidate"]==.55 and result["ready"]==.60
    assert result["boundary"]==dict(method="guarded1",candidate=.55,cue="boundary",
                                    early_ms=50.,blocked=0)
    audit.append(frame,image,image,[t,t],BLADE[:2],(mark,mark),True)
    audit.append(frame,None,image,[t,t],BLADE[:2],(mark,mark),True)
    assert not audit.recent and not audit.locked


def test_coupled_texture():
    a = np.random.default_rng(8).integers(0,255,(89,73),dtype=np.uint8)
    assert fingers((a,0),(np.roll(a,8,axis=0),0),.5)=="attached"
    assert fingers((a,0),(a,0),.5)=="separate"
    flat = np.zeros_like(a)
    assert fingers((flat,0),(flat,0),.5) is None


@pytest.mark.parametrize("visible,repeat,expected",[
    (True,False,"rejoin"),(False,False,"wrist_gap"),(False,True,None)])
def test_gap_uses_distinct_wrist_exposures(visible,repeat,expected):
    d = Rejoin(BLADE,[])
    for i in range(12):
        t = i/20
        stamp = .50 if repeat and i==11 else t
        d.timing.append([stamp,stamp])
        mark = [390,160,20] if i<10 else [405,225,20] if visible and i==11 else None
        wrist = [320,120 if i<10 else (140 if i==10 else 191),23]
        height = d.observe(t,mark,wrist,BLADE[:2])
    assert d.cue==expected
    assert d.released==bool(expected)
    if not visible:
        assert height is None


@pytest.mark.parametrize("released",[True,False])
def test_bounded_shadow_discards_mismatched_replay(released):
    audit = ProfileComparison(BLADE,False)
    still = render(0)
    gray = cv2.cvtColor(still,cv2.COLOR_BGR2GRAY)
    for i in range(40):
        t = i/20
        mark = [390,160,20]
        audit.append((t,gray,IDENTITY),still,still,[t,t],BLADE[:2],(mark,mark),i)
    assert len(audit.recent)==18
    result = audit.finish(released)
    if released:
        assert result is None
    else:
        assert result["frames"]==18 and result["candidate"] is None
        assert result["boundary"]["early_ms"] is None
        assert result["boundary"]["candidate"] is None
    assert not audit.recent and not audit.locked
