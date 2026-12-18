from types import SimpleNamespace
import numpy as np
import pytest
from scripts.continual import gravity_axis as drive, vertical_scope as scope
from scripts.continual import face_rotation as face, axis_rehearsal as timing


def test_slope_drops_the_task_mean_and_ignores_output_labels():
    x = np.linspace(-2.,1.,12)
    z = dict(a=np.zeros(12),won=np.arange(12)<8,incoming=np.zeros((12,3)),velocity=np.zeros((12,3)))
    z['incoming'][:,2] = x
    z['velocity'][:,2] = np.where(z['won'],1.-.03*x,3.+.2*x)
    assert drive.fit(z,'success')==pytest.approx(-.03)
    assert drive.fit(z,'mistakes')==pytest.approx(.2)
    assert drive.fit(z,'shuffled')!=drive.fit(z,'success')
    np.testing.assert_allclose(z['incoming'][:,2],x)
    assert drive.fit(z,'frozen')==drive.fit(z,'empty')==drive.fit(z,'success')
    with pytest.raises(ValueError):
        drive.estimate([1.,1.],[1.,2.])


def test_replacement_only_changes_normal_response():
    n = np.array([-.8,.6,0.])
    old = np.array([[1.,2.,3.]])
    p = SimpleNamespace(axis=n,effect=np.array([[.1],[-.5]]))
    p.update = lambda packet:setattr(p,'cue',old.copy())
    drive.install(p,-.04)
    p.update((20,None,np.array([3.,4.,-1.5])))
    assert float(p.cue[0]@n)*p.effect[0,0]==pytest.approx(.06)
    assert p.effect[1,0]==-.5
    np.testing.assert_allclose(np.cross(p.cue,n),np.cross(old,n))


def test_shared_slope_does_not_reward_reversed_data():
    pairs = [(i,20.-.1*i) for i in range(10)]
    assert scope.compare(pairs,-.1)['passed']
    assert not scope.compare(pairs,.1)['passed']
    assert not scope.compare(pairs[:7],-.1)['passed']


def test_nominal_integral_preserved_without_saturation():
    tangent = np.eye(6,5)
    arm = SimpleNamespace(tangent=lambda q:tangent)
    limits = np.stack([np.full(5,.08),np.full(5,-3.),np.full(5,3.)])
    u = np.random.default_rng(590).uniform(-.1,.1,(46,5))
    batch = face.issue(arm,limits,np.zeros(5),u,29.4)
    np.testing.assert_array_equal(batch[0],u)
    np.testing.assert_array_equal(batch[2,:15],u[:15])
    np.testing.assert_allclose(batch[2,:29].sum(0),u[:29].sum(0))
    np.testing.assert_allclose(batch[2]+batch[3],2*u,atol=1.e-12)
    assert np.linalg.norm(batch[2,23:31,3:])<np.linalg.norm(u[23:31,3:])


def test_duplicate_preflight_remains_first(monkeypatch,tmp_path):
    (tmp_path/'frames.json').write_text('[]')
    previous = timing.mount.motor
    monkeypatch.setattr(timing.checked.content,'stamps',lambda *_:None)
    monkeypatch.setattr(timing.checked.content,'screen',lambda _:dict(first_pair=1))
    assert timing.check(tmp_path,'online',2000000,0.)['blocked']=='duplicate_image'
    assert timing.mount.motor is previous
