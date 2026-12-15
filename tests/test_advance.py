import numpy as np
from scripts.continual import advance_score as s


def test_normal_action_repeated_under_aligned_reference():
    # Identical pretrigger and onset held continuously at the target.
    q = np.array([.1,-1.,-.7,.3,.25])
    limits = np.array([[.05]*5,[-2.]*5,[2.]*5])
    opt = np.zeros((1,21))
    opt[0,0] = .3
    opt[0,7:12] = q
    opt[0,16] = 1.
    opt[0,19] = -.1
    class Still:
        def pose(self,q):
            return np.array([[0.,0.,1.,0.,1.,0.]])
        def tangent(self,q):
            return np.eye(6,5)
    ref = dict(ref=q)
    _,tapes = s.job.motions(ref,ref,limits,opt,Still(),np.zeros((s.job.LEAD,5)))
    np.testing.assert_array_equal(tapes[0],tapes[1])
    assert not tapes.any()


def test_native_recount():
    d = s._read(s.ROOT/'results.json')
    assert d==s.report()
    stats = d['stats']['shallow']
    assert stats['all_nine']['coverage']==[5,14,14,19,20]
    assert stats['all_nine']['paired']==[47,65,43,25]
    assert stats['legal']['coverage'][:3]==[11,20,22]
