import itertools
import numpy as np
from scripts.continual import braking as b, braking_score as score


def test_control_reaches_knots_with_independent_brake_and_bounds():
    limits = np.tile(np.array([.08,-1.,1.])[:,None],(1,6))
    z = np.zeros((2,15))
    z[1,13] = -2.
    u = b.motion(np.zeros(6),limits,np.array([.2,-.8,-.8,.4,.1]),20,z)
    assert u.shape==(2,32,5) and np.max(abs(u))<=.8
    assert np.max(abs(np.cumsum(u,axis=1)*.08))<=1.+1.e-10
    np.testing.assert_array_equal(u[0,:18],u[1,:18])
    assert u[1,16,3]>0 and u[1,18,3]<0


def test_expected_coverage_and_training_vote():
    x = np.array([[1,1,1,0,0],[1,1,1,0,0],[0,0,0,1,1]],bool)
    assert score.order(x,'coverage')[1]==3 and score.order(x,'frequency')[1]==1
    for k in range(1,6):
        outcomes=[x[:,[0,*p]].any(1).sum() for p in itertools.permutations(range(1,5),k-1)]
        np.testing.assert_allclose(score.expected(x,k),np.mean(outcomes))


def test_report_and_archived_motions():
    r = score.report()
    assert r==b.read(b.ROOT/'results.json')
    with np.load(b.DATA) as d:
        np.testing.assert_array_equal(d['z'],b.innovations())
        assert d['win'].shape==(34,127)
        for i in range(34):
            u = b.motion(d['ref'][i],d['limits'],d['pose'][i],d['eta'][i],d['z'])
            assert np.max(abs(u))<=.8
            q = d['ref'][i,:5]+d['limits'][0,:5]*u.cumsum(1)
            assert np.all(q>=d['limits'][1,:5]-1.e-10)
            assert np.all(q<=d['limits'][2,:5]+1.e-10)
