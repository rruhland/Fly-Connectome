from types import SimpleNamespace
import numpy as np
import pytest
from scripts.continual import effect_resolution as drive, margin_readout as teacher
from scripts.continual import inverse_mix as model, fixed_retest as retest, static_scene as scene
from scripts.continual.achieved_motion import Policy


def test_effort_unit_scales_with_observed_scatter():
    x = np.ones(6)
    y = .9*x+np.array([-.1,.1]*3)
    scale = drive.resolution(x,y)
    assert scale==pytest.approx(.14826/1.9)
    assert drive.resolution(x*2,y*2)==pytest.approx(2*scale)
    assert drive.resolution(x,x)==0.
    with pytest.raises(ValueError):
        drive.resolution(x,-x)


def test_effort_independent_of_arrival_speed():
    p = SimpleNamespace(effect=np.array([[.03],[-.5]]),axis=np.array([0.,0.,1.]))
    def update(v):
        p.cue = np.array([[.12,.03,v]])
    p.update = update
    drive.install(p,.1)
    for v in (.5,2.,.8):
        p.update(v)
        assert p.effect[0,0]*(p.cue@p.axis)[0]==pytest.approx(.1)
        assert p.effect[1,0]==-.5


def test_inactive_constraints_have_zero_cost():
    np.testing.assert_array_equal(teacher.hinge(np.eye(3),-np.ones(3)),np.zeros(3))
    np.testing.assert_allclose(teacher.hinge(np.eye(2),np.array([3.,-9.])),[1.,0.])


def test_geometry_penalizes_shot_into_net_and_edge():
    base = dict(position=[0.,-1.5,1.],exit=[0.,3.,3.],radial=.01)
    z = teacher.margins([base,dict(base,radial=.09,exit=[0.,2.,0.])])
    assert z[0,0]>0>z[1,0] and z[0,-1]>0>z[1,-1]


def test_mixed_inverse_uses_each_outcome_after_prediction():
    prior = Policy(np.ones(5))
    m = model.Mix(prior)
    rng = np.random.default_rng(577)
    for i in range(39):
        q,ref,u = rng.normal(size=(3,5))
        m.observe(q,ref,True)
        if i==1:
            assert m.trace[0][2]==pytest.approx(m.trace[0][3])
        assert np.all((m.w>=0)&(m.w<=1))
        assert np.allclose(m.target,m.old+(m.quick-m.old)*m.w[:,None])
        m.record(u)
    assert m.trace[-1][1]==32 and prior.n==0 and len(m.trace)==38
    assert np.any(m.w>0)


def test_replication_crosses_mount_sign_and_uses_new_releases():
    for i in range(4):
        rig,a,new = retest.condition(i)
        original,b,old = model.panel.condition(i)
        assert rig==original and a*b<0 and new[0]!=old[0]
        assert new[1][0]['damping']!=old[1][0]['damping']


def test_detect_repeats_even_if_only_one_camera_stalls():
    assert scene.screen([(1,3),(2,4)])['first_pair'] is None
    assert scene.screen([(1,3),(2,3),(2,4)])==dict(pairs=3,outside=1,wrist=1,first_pair=1)
    with pytest.raises(ValueError):
        scene.screen([(1,2)])


def test_checked_rehearsal_rejects_static_content_before_loading_controls(tmp_path):
    from scripts.continual.checked_rehearsal import check
    (tmp_path/'frames.json').write_text('[{"file":"one.npy"},{"file":"one.npy"}]')
    np.save(tmp_path/'one.npy',np.zeros((2,480,640,3),dtype=np.uint8))
    result = check(tmp_path,'online',2_000_000,0.)
    assert result['blocked']=='duplicate_image' and not result['rehearsed']


def test_checked_rehearsal_preserves_expiry(tmp_path,monkeypatch):
    from scripts.continual import checked_rehearsal as checked
    (tmp_path/'frames.json').write_text('[{"file":"one.npy"},{"file":"two.npy"}]')
    (tmp_path/'control.json').write_text('{}')
    for i,name in enumerate(('one','two')):
        np.save(tmp_path/(name+'.npy'),np.full((2,480,640,3),i,dtype=np.uint8))
    monkeypatch.setattr(checked.rehearsal.guard,'replay',lambda *args:dict(reason='expired'))
    assert checked.check(tmp_path,'frozen',2_000_000,0.)['blocked']=='expired'
