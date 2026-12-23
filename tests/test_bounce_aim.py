"""Guide geometry and camera-frame consistency without any device access."""
import cv2
import numpy as np
import pytest

from scripts.bouncing.aim_score import placement
from scripts.bouncing.outline_audit import project
from scripts.bouncing.plumb_score import camera_axes
from scripts.continual.bounce_aim import aim, axes, inclination, reframe
from scripts.continual.bounce_guide import guide, preview_ring
from scripts.continual.bounce_scene import normalize


def disk(degrees):
    rot = camera_axes(*np.deg2rad([30.,9.,degrees]))
    center = np.array([.07,.11,.65])
    points = project(center,rot[:,2],600.)
    xy,(a,b),angle = cv2.fitEllipse(points.astype(np.float32))
    t = np.deg2rad(angle)
    rotation = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    shape = rotation@np.diag([(a/2)**2,(b/2)**2])@rotation.T
    return center,rot,(*xy,b/2),dict(blade=xy,shape=shape)


@pytest.mark.parametrize("degrees",[-13.,-6.,6.,13.])
def test_aim_removes_sideways_offset_on_a_level_disk(degrees):
    center,rot,blade,row = disk(degrees)
    plain = guide(blade,.20)
    ring = aim(blade,.20,[row]*3)
    assert ring[1:]==plain[1:]
    p = placement(center,rot,600.,plain)
    q = placement(center,rot,600.,ring)
    assert np.linalg.norm(q[:2])<.003<np.linalg.norm(p[:2])
    xyz = center+rot@q
    assert np.allclose([320.,240.]+600*xyz[:2]/xyz[2],ring[:2])


def test_only_stable_visible_outlines_can_change_the_hint():
    _,_,blade,r = disk(-12.)
    _,_,_,other = disk(12.)
    for rows in ([r]*2,[r,r,r,other],[{}]*4,[dict(r,shape=np.eye(2))]*3):
        assert aim(blade,.20,rows)==guide(blade,.20)
    assert aim((100.,100.,80.),.20,[r]*3) is None
    assert axes(blade,None) is None
    with pytest.raises(ValueError):
        axes(blade,.4)


@pytest.mark.parametrize("perspective",[False,True])
def test_marks_outline_and_raw_pixel_sampling_move_together(perspective):
    _,_,blade,r = disk(12.)
    turn = axes(blade,inclination(blade,[r]*3))
    transform = np.array([[1.,.01,3.],[0.,.99,-4.],[.0001,-.0001,1.]])
    if not perspective:
        # Scene uses estimateAffinePartial2D (uniform scale and rotation).
        transform = np.array([[.99,.01,3.],[-.01,.99,-4.]])
    raw = np.array([415.,126.,20.])
    ball,c,m = normalize(transform,raw,r["blade"],r["shape"])
    marks = dict(ball=ball,blade=c,shape=m,transform=transform,scene=5)
    new = reframe(marks,turn)
    b,d,s = normalize(new["transform"],raw,r["blade"],r["shape"])
    for k,value in (("ball",b),("blade",d),("shape",s)):
        assert np.allclose(new[k],value)
    assert np.allclose(marks["ball"],ball)
    assert preview_ring((5,new["ball"]),new,(480,640))==(415,126,20)
    assert reframe(marks,None) is marks
    assert reframe(dict(ball=None,transform=None),turn)["transform"] is None


def test_hint_and_descent_align_with_same_estimated_axis():
    _,_,blade,r = disk(-11.)
    turn = axes(blade,inclination(blade,[r]*3))
    ring = aim(blade,.23,[r]*3)
    assert np.allclose(turn@[*blade[:2],1.],[*blade[:2],1.])
    direction = np.subtract(ring[:2],blade[:2])
    for fraction in (0.,.5,1.):
        center = blade[:2]+fraction*direction
        mark = reframe(dict(ball=[*center,18.]),turn)["ball"]
        assert mark[0]==pytest.approx(blade[0])
        assert mark[2]==18.


def test_direction_shadow_requires_matched_replay_and_keeps_no_pixels():
    import json
    from scripts.bouncing.profile_comparison import ProfileComparison
    from scripts.continual.bounce_scene import IDENTITY
    _,_,blade,reference = disk(7.)
    color = np.full((480,640,3),140,np.uint8)
    gray = cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)
    for released,refs in ((False,[reference]*3),(False,[{}]*3),(True,[reference]*3)):
        audit = ProfileComparison(blade,False,references=refs)
        for i in range(11):
            t = i/20
            mark = [blade[0],blade[1]-202,19.]
            audit.append((t,gray,IDENTITY),color,color,[t,t],blade[:2],(mark,mark),True)
        result = audit.finish(released)
        assert not audit.recent and not audit.locked
        if released:
            assert result is None
        elif refs[0]:
            assert result["direction"]==dict(method="direction1",
                slope=round(inclination(blade,refs),5),edge=None,guarded=None)
            json.dumps(result,allow_nan=False)
        else:
            assert "direction" not in result and result["ready"] is None


def test_axis_change_survives_replacement_of_first_capture(monkeypatch):
    from types import SimpleNamespace
    from scripts.bouncing.aim_score import Comparison, Current
    _,_,blade,r = disk(12.)
    matrix = axes(blade,inclination(blade,[r]*3))
    view = SimpleNamespace(observe=lambda:dict(ball=[390.,160.,20.],transform=np.eye(3)))
    panel = Comparison({},False,"aligned20")
    panel.rigs["relative"] = SimpleNamespace(scene=view)
    panel.axes["relative"] = matrix
    panel.release["relative"] = {}
    cam = SimpleNamespace()
    monkeypatch.setattr(Current,"prepare",lambda *args:None)
    panel.prepare(cam,"relative")
    for i in range(6):
        cam.capture = lambda:view.observe()
        sample = cam.capture()
        assert np.allclose(sample["transform"],matrix)
    assert panel.release["relative"]["oriented"]==6
