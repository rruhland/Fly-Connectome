import numpy as np
from scripts.continual import pitch as p, pitch_score as score


def test_two_constraints_and_norm_control():
    jac = np.zeros((6,5))
    jac[2,1:4] = [.4,.3,.2]
    offsets = p.directions(jac)
    np.testing.assert_array_equal(offsets[0],np.zeros(5))
    np.testing.assert_array_equal(offsets[:,[0,-1]],0.)
    np.testing.assert_allclose(np.linalg.norm(offsets[1:9],axis=1),np.linalg.norm(offsets[9:],axis=1))
    assert np.max(abs(offsets))<=.60000000001
    for (height,pitch),q in zip(p.GRID[1:],offsets[1:9],strict=True):
        achieved = np.array([jac[2]@q,q.sum()])
        desired = np.array([height,pitch])
        ratio = np.linalg.norm(achieved)/np.linalg.norm(desired)
        assert 0<ratio<=1.000000001
        np.testing.assert_allclose(achieved,ratio*desired,atol=1.e-12)


def test_local_transfer_uses_twelve_with_stable_ties():
    x = np.arange(25)[:,None]
    wins = np.zeros((25,9),bool)
    wins[:12,[0,3]] = True
    wins[12:,5] = True
    out = score.choose(x,wins,x[[0,24]])
    np.testing.assert_array_equal(out['fixed'],[5,5])
    np.testing.assert_array_equal(out['local'],[0,5])


def test_recompute_pitch_screen():
    assert score.report()==p.read(p.ROOT/'results.json')
