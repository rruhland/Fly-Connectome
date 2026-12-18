import numpy as np
import pytest
from scripts.continual import cause_grid as grid,cause_grid_score as score,roll_memory as motor
from scripts.continual import grid_pose as tool,grid_pose_score as fixture,plane_check as plane


def setup():
    q = np.array([.01687,-.4924,-.48474,.97715,-.73631])
    arm = grid.study.snapshot.restore().arm
    camera = fixture.prior.camera(grid.prior.RIGS[0])
    return arm,q,camera


def test_all_condition_crosses_and_no_release_change():
    keys = set()
    for i in range(16):
        rig,angle,(release,(p,delay)) = grid.condition(i)
        assert delay==2 and release==grid.RELEASE
        keys.add((rig,angle,p['delay_steps'],p['friction']))
    assert len(keys)==16


def test_shadow_freezes_previous_forecasts():
    m = score.Shadow(np.array([.01,0,0]),1.8)
    n = np.array([0.,0.,1.])
    m.update(6,12,np.array([0.,0.,-2.]),n)
    previous = m.snapshot()
    m.update(19,40,np.array([.06,0.,-1.8]),n)
    np.testing.assert_allclose(previous,[[0.,0.],[0.,0.],[0.,0.],[.036,0.]])
    np.testing.assert_allclose(m.snapshot()[1:3],[[.06,0.],[.02,0.]])


def test_one_axis_update_after_encounter_only():
    arm,q,_ = setup()
    m = motor.Bias(arm,q,1.25,1.8,True)
    fixed = motor.Bias(arm,q,1.25,1.8,False)
    normal = np.array([0.,0.,1.])
    v = .04*m.axis-2.*normal
    for t in (1,3,7):
        np.testing.assert_array_equal(m.read(t,13,v,normal),fixed.read(t,13,v,normal))
    assert not m.history
    delta = m.read(21,40,v,normal)-fixed.read(21,40,v,normal)
    assert m.axis@delta>0 and np.linalg.norm(np.cross(delta,m.axis))<1.e-12
    assert len(m.history)==1 and not fixed.history
    m.read(23,41,v,normal)
    assert len(m.history)==1


def test_flat_landmarks_recover_known_tilt_and_reject_bad_input():
    arm,q,camera = setup()
    p = grid.mount.Survey(arm,-1.).pose(q)[0,:3]
    R = fixture.Rotation.from_euler('y',1.,degrees=True)
    fit,_ = plane.fit(camera,camera.project(R.apply(plane.DOTS)+p)[:,:2])
    np.testing.assert_allclose(fit,R.apply([0,0,1]),atol=1.e-8)
    with pytest.raises(ValueError):
        plane.fit(camera,np.zeros((9,2)))


def test_dense_dots_reject_ambiguous_order_and_blank_frame():
    arm,q,camera = setup()
    image,corners = fixture.scene(camera,arm,q,-.85,29.,np.random.default_rng(113))
    a = tool.measure(camera,image,corners,arm,q)
    assert abs(a['roll_deg']+.85)<.6
    with pytest.raises(ValueError):
        tool.measure(camera,image,corners[[0,2,1,3]],arm,q)
    with pytest.raises(ValueError):
        tool.measure(camera,np.zeros_like(image),corners,arm,q)
    assert tool.template()==(tool.ROOT/'dots.svg').read_text()
