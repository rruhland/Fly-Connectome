import numpy as np
import pytest

from scripts.continual import encounter_clock as clock,mirror_memory as mirror,miss_field as field
from scripts.continual import moving_encounter as exchange


def test_reflected_motion_is_an_involution_and_clipped_steps_are_effective():
    rng = np.random.default_rng(536)
    train = rng.normal(size=(8,7)),rng.uniform(-.8,.8,(8,46,5))
    for original,twice in zip(train,mirror.mirror(mirror.mirror(train))):
        np.testing.assert_array_equal(original,twice)
    limits = np.array([[.5]*5,[-1.]*5,[1.]*5])
    ref = np.ones(5)
    reflected = mirror.effective(train,ref,limits)[1]
    for i in range(8):
        q = ref.copy()
        for u,y in zip(train[1][i],reflected[i]):
            r = np.clip(q+.5*u,-1.,1.)
            np.testing.assert_allclose(q+.5*y,r)
            q = r


def test_straight_approach_measured_before_crossing_without_departure():
    pose = np.array([0.,0.,0.,0.,0.,1.])
    def row(t):
        dt = t/60
        return t,np.array([.03,0,.18-dt-4.905*dt**2,0,0,-1.-9.81*dt]),pose,pose,None
    item, = clock.encounters(map(row,range(8)),1,0,0)
    assert item['t']==2
    info = item['event']
    assert info['moving']==pytest.approx(info['still'])
    assert info['moving']==pytest.approx(60*((1+19.62*.154)**.5-1)/9.81-2,abs=.01)
    assert clock.label(item['samples'],info['axis'])[1] is False
    won,turn,dx = field.lesson(item,np.tile(pose,(8,1)),False)
    assert not (won or turn)
    np.testing.assert_allclose(dx,[.03,0.])


def test_turn_is_not_a_win_and_missing_is_not_zero_velocity():
    pose = np.array([0.,0.,0.,0.,0.,1.])
    a = np.array([.01,0.,.08,0.,0.,-1.])
    b = np.array([.01,0.,.09,0.,0.,1.])
    samples = [(2,a,pose[:3]),(7,b,pose[:3])]
    when,turned = clock.label(samples,pose[3:])
    assert when==2 and turned
    window = dict(samples=samples,event=dict(axis=pose[3:]))
    won,turn,_ = field.lesson(window,np.tile(pose,(8,1)),False)
    assert turn and not won


def test_missing_return_and_success_write_opposite_evidence():
    q = np.zeros(6)
    v = field.Field('carry')
    failure = (False,False,np.array([.1,-.05]))
    v.observe(q,None)
    assert not v.data
    v.observe(q,failure)
    np.testing.assert_allclose(v.read(q),[.05,-.025])
    v.observe(q,(True,True,np.ones(2)))
    np.testing.assert_allclose(v.read(q),np.array([.1,-.05])/3)
    v.observe(q,(False,True,np.ones(2)))
    np.testing.assert_allclose(v.read(q),np.array([.1,-.05])/4)


def test_clock_uses_registered_face_and_ignores_initial_plane():
    class Arm:
        def pose(self,q):
            return np.array([[0.,0.,q[0],0.,0.,1.]])
    def read(unused):
        f = exchange.Face(Arm(),'moving')
        for t in (5,7,9):
            f.body(np.zeros(5))
            r = f.update(t,[0.,0.,.24-.02*t,0.,0.,-1.2],unused)
        return r
    first,second = read(1.),read(100.)
    for a,b in zip(first,second):
        np.testing.assert_array_equal(a,b)
