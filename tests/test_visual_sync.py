import numpy as np
from scripts.continual import visual_sync as sync


def test_learning_switch_and_reset():
    d = sync.Delay('reset')
    displacements = np.outer(sync.AGES,[.01,0.,.02])
    d.update(displacements[6],displacements)
    assert d.age==6
    for _ in range(8):
        d.update(displacements[0],displacements)
    assert d.age==0
    d.reset()
    assert d.age==3 and d.n==9
    d.update(np.ones(3),np.zeros((9,3)))
    assert d.age==3 and d.n==9


def test_fixed_and_last():
    relative = np.outer(sync.AGES,[.02,0.,-.02])
    for k,target in [('fixed',3),('latest',2)]:
        d = sync.Delay(k)
        for a in (1,5,2):
            d.update(relative[a],relative)
        assert d.age==target


def test_delay_from_differences_ignores_spatial_shift(monkeypatch):
    class Body:
        def pose(self,q):
            return q[None]
    monkeypatch.setattr(sync.stereo,'locate',lambda r,m:r)
    tr = sync.Tracker(Body(),None,'carry')
    tr.point()
    h = np.arange(20)[:,None]**2*np.array([[.003,.001,0.,0.,0.]])
    for t,q in enumerate(h):
        v = h[t-4,:3]+[.12,-.3,.9] if t>=8 and t%4==0 else None
        tr.step(q,v)
    assert tr.delay.age==4


def test_movement_revises_from_issued_history():
    limits = np.array([np.full(5,.08),np.full(5,-2.),np.full(5,2.)])
    m = sync.Movement(np.full((46,5),.15),26.,limits)
    ref = np.zeros(5)
    for t in range(20):
        u = m.step(ref,0 if t<7 else 6)
        ref += u*limits[0]
        assert abs(u).max()<=.8
        np.testing.assert_allclose(m.issued*limits[0],ref)
    assert (ref>20*.15*.08).all()
