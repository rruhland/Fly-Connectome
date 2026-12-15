import numpy as np
from scripts.continual import arc_family as a,arc_family_score as s


def test_radius_preserves_inclination_and_bounds_pan():
    for x in np.linspace(-.16,.16,33):
        q,v,t,dt = a.target([x,1.3,.35,.2,-3.,0.])
        np.testing.assert_allclose(q[1:4].sum(),-1.8)
        assert abs(q[0])<1. and -1.e-12<=dt<=2 and t==22.5
        assert v[1]>0.


def test_refresh_respects_already_sent_commands():
    class Opt:
        @staticmethod
        def flight(x):
            return [-.04,1.34,.27,0.,-3.,.3]
    f = [.01,1.31,.35,.2,-3.,.4]
    w = dict(ticks=[dict(x=None)]*6+[dict(x=[0,0,0,0,-3.,0])])
    u,_ = a.issue(None,Opt,None,w,f,None,np.zeros(5),np.array([[.08]*5,[-2.]*5,[2.]*5]))
    np.testing.assert_array_equal(u[1][:6],u[2][:6])
    assert np.any(u[1][6:]!=u[2][6:])


def test_arc_paired_scores():
    out = s.report()
    assert out==s._read(s.ROOT/'results.json')
    assert out['passed']==['refresh']
    for p in out['panels']:
        assert p['roles']['refresh']['legal']['displaced']==0
        assert p['roles']['refresh']['stable']['total']==p['stable']
