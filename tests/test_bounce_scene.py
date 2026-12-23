import cv2
import numpy as np
import pytest

from scripts.bouncing.desk import Desk, DeskFrames
from scripts.bouncing.scene_score import background, trial
from scripts.continual.bounce_scene import Scene, normalize


def test_inverse_restores_position_radius_and_ellipse():
    rotate = cv2.getRotationMatrix2D((320,240),4,1.08)
    rotate[:,2] += [24.,-18.]
    shape = np.diag([76**2,19**2])
    blade = np.array([370.,380.])
    ball = (370.,170.,20.)
    observed = normalize(rotate,ball,blade,shape)
    restored = normalize(cv2.invertAffineTransform(rotate),*observed)
    for a,b in zip(restored,(ball,blade,shape)):
        np.testing.assert_allclose(a,b,atol=1.e-8)


def test_sudden_translation_and_tilt_do_not_hide_motion_of_the_ball():
    a = background(94923)
    scene = Scene()
    scene.locate(a)
    transform = cv2.getRotationMatrix2D((320,240),-3,1.)
    transform[:,2] += [36,20]
    for y in (150,170,210,250):
        b = a.copy()
        cv2.circle(b,(385,y),20,(20,112,245),-1)
        shifted = cv2.warpAffine(b,transform,(640,480))
        obs = scene.observe(shifted,(*transform@[385,y,1],20.),None,None)
        assert obs["scene"]==1
        np.testing.assert_allclose(obs["ball"],[385,y,20],atol=2.)


def test_occlusion_abstains_then_establishes_a_separate_view():
    a = background(94924)
    blank = np.zeros_like(a)
    scene = Scene()
    scene.locate(a)
    for _ in range(2):
        out = scene.observe(blank,[12,13,19],[345,350],np.eye(2))
        assert out["scene"]==1 and out["ball"] is out["blade"] is out["transform"] is None
    np.testing.assert_allclose(scene.locate(a),np.eye(2,3))
    for _ in range(3):
        scene.locate(blank)
    assert scene.generation==2
    assert scene.locate(a) is not None and scene.generation==3


def test_featureless_camera_shift_reacquires_only_while_waiting():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    from scripts.bouncing.desk_score import HOME
    scene = Scene()
    wall = np.zeros((480,640,3),np.uint8)
    def row(y):
        r = scene.observe(wall,(350,y-200,21),[350,y],np.diag([79**2,21**2]))
        assert not r["texture"]
        return dict(registered=r)
    data = dict(table=[row(350) for _ in range(9)])
    rig = Desk.acquire(Arm(),HOME,data,True)
    assert not rig.changed(data,waiting=True)
    data["table"].append(row(370))
    assert rig.changed(data,waiting=True)
    assert not rig.changed(data,waiting=False)
    data["table"].extend(row(370) for _ in range(3))
    new = Desk.acquire(Arm(),HOME,data,True)
    assert not new.changed(data,waiting=True) and new.blade[1]==370


def test_new_drop_cannot_inherit_the_raised_blade_from_the_previous_stroke():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    from scripts.bouncing.desk_score import HOME
    def row(i,y):
        return dict(stamp=i*.05,registered=dict(scene=1,texture=True,blade=[385,y],
                                               shape=np.diag([56**2,18**2])))
    rows = [row(i,333.5) for i in range(10)]
    rows.extend([row(10,352.7),row(11,352.7),row(11,352.7)])
    data = dict(table=rows)
    assert Desk.acquire(Arm(),HOME,data,False).blade[1]==333.5
    with pytest.raises(ValueError):
        Desk.acquire(Arm(),HOME,data,False,since=.45)
    rows.append(row(12,352.7))
    fresh = Desk.acquire(Arm(),HOME,data,False,since=.45)
    np.testing.assert_allclose(fresh.blade,[385,352.7,56])


def test_registered_and_raw_coordinates_stay_separate():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    from scripts.bouncing.desk_score import HOME
    def row(t,scene,x):
        raw = dict(stamp=t,mode="auto",fast=True,blade=[450,400],ball=[460,210,19])
        raw["registered"] = dict(scene=scene,transform=np.eye(2,3),ball=[x,160,20],
                                 blade=[x,370],shape=np.diag([76**2,18**2]))
        return raw
    data = dict(table=[row(i/30,1,370) for i in range(1,7)],arm=[])
    rig = Desk.acquire(Arm(),HOME,data,True)
    assert rig.scene==1 and rig.blade[0]==370
    frames = DeskFrames(rig.blade,0.)
    bubbles = list(frames.take(data,.16))
    assert bubbles[-1][2]==[370,370] and bubbles[-1][-1][0]==[370,160,20]
    assert len(frames.transforms)==len(bubbles)
    assert data["table"][0]["ball"]==[460,210,19]
    data["table"].append(row(.24,2,405))
    assert rig.changed(data)
    with pytest.raises(ValueError):
        Desk.acquire(Arm(),HOME,data,True)
    data["table"].extend([row(.27,2,405),row(.30,2,405)])
    assert Desk.acquire(Arm(),HOME,data,True).blade[0]==405


@pytest.mark.parametrize("move",["nod","turn","sweep"])
def test_pixel_release_and_held_control(move):
    for held in (False,True):
        r = trial(94916,"fast",move,held)
        assert (r["aligned"] is None)==held
        if not held:
            assert r["aligned"]>=0
        if move=="nod":
            assert r["fixed"]<0
