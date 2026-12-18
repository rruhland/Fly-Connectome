from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scripts.continual import ball_effect,achieved_motion


def test_table_rotation_and_broken_pairing():
    with np.load(Path('artifacts/cl166_impact_readout/observations.npz')) as z:
        data = dict(z)
    a = ball_effect.fit(data)
    assert np.linalg.norm(ball_effect.fit(data,True)-a)>.2
    for name in ('n','incoming','velocity','target'):
        data[name] = data[name][...,[1,2,0]]
    np.testing.assert_allclose(ball_effect.fit(data),a,atol=1.e-12)


def test_clock_bound_and_memory_isolation():
    arm = SimpleNamespace(pose=lambda q: np.array([[0,0,0,0,0,1.]]),
                          tangent=lambda q: np.eye(6,5))
    limits = np.array([[.08]*5,[-2.]*5,[2.]*5])
    initial = achieved_motion.Policy(limits[0])
    players = [ball_effect.Player(arm,limits,initial,np.array([[.45,.55],[-1.,1.]]),.14,flag)
               for flag in (False,True)]
    for player in players:
        for i in range(10):
            t = i/60
            x = None if i%2==0 else np.array([.025,0,.23-4.905*t*t,0,0,-9.81*t])
            u = player.step(x,np.zeros(5))
            if i<5:
                assert not any(u)
            assert max(abs(u*limits[0]*60))<=np.deg2rad(55)+1.e-12
        assert any(u)
    assert initial.n==players[0].model.n==0
    assert players[1].model.n>0
