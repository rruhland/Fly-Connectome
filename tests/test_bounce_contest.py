"""Disambiguation of two red contours and local color under occlusion."""
import cv2
import numpy as np
import pytest

from scripts.continual.bounce_contest import contest_face
from scripts.continual.bounce_crescent import Fall, displaced, strip
from scripts.continual.bounce_desk import red_mask
from scripts.continual.bounce_rim import rim_face, support
from scripts.continual.bounce_scene import IDENTITY


def clutter():
    image = np.full((480,640,3),68,np.uint8)
    red = (25,35,175)
    cv2.ellipse(image,(315,315),(77,14),-9,0,360,red,-1)
    return image


def test_complete_wide_rim_beats_larger_irregular_component():
    image = clutter()
    red = (25,35,175)
    cv2.ellipse(image,(454,410),(58,20),10,0,360,red,-1)
    cv2.rectangle(image,(434,380),(470,450),red,-1)
    center,shape = rim_face(image)
    assert center[0]>440
    assert support(red_mask(cv2.GaussianBlur(image,(5,5),0)),center,shape)<48
    blade,outline = contest_face(image)
    np.testing.assert_allclose(blade,[315,315],atol=1)
    assert np.sqrt(np.linalg.eigvalsh(outline)[-1])==pytest.approx(77,abs=2)


def test_keep_supported_first_choice_and_abstention():
    image = clutter()
    cv2.ellipse(image,(454,410),(56,32),10,0,360,(25,35,175),-1)
    for a,b in zip(rim_face(image),contest_face(image)):
        np.testing.assert_array_equal(a,b)
    assert contest_face(np.zeros_like(image))==(None,None)


def observation(down,color=(22,125,225),gain=1.):
    image = np.full((320,480,3),80,np.uint8)
    texture = np.random.default_rng(46).integers(35,154,(60,85),dtype=np.uint8)
    image[32:92,195:280] = texture[:,:,None]
    cv2.circle(image,(240,100+down),20,color,-1)
    return np.clip(image.astype(np.float32)*gain,0,255).astype(np.uint8)


def gap(motion=True,duplicate=False):
    detector = Fall([240,291,74],[])
    for i in range(12):
        t = i/20
        down = 48 if motion and i==11 else 0
        image = observation(down)
        detector.frame = t,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),IDENTITY
        detector.color = image
        stamp = .5 if duplicate and i==11 else t
        detector.timing.append([stamp,stamp])
        detector.observe(t,[240,100,20] if i<11 else None,
                         [320,80 if i<11 else 132,24],[240,291])
    return detector


@pytest.mark.parametrize("color",[(22,125,225),(225,112,31),(230,230,230)])
def test_learn_held_color_through_light_change(color):
    before = strip(observation(0,color),IDENTITY,240,100,20)
    after = strip(observation(48,color,.55),IDENTITY,240,100,20)
    assert displaced(before,after)[0]==pytest.approx(2.4,abs=.1)
    assert displaced(before,strip(observation(0,color,.55),IDENTITY,240,100,20)) is None


def test_local_evidence_requires_both_views():
    assert gap().cue=="local"
    assert not gap(False).released
    assert not gap(duplicate=True).released
    assert strip(observation(0),IDENTITY,20,100,20) is None
    assert strip(observation(0),np.zeros((2,3)),240,100,20) is None
