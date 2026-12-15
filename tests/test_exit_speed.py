import numpy as np
from scripts.continual import exit_speed_score as s


def test_recompute_speed_intervention():
    report = s._read(s.ROOT/'results.json')
    assert report==s.report()
    assert report['bias']['below']==report['bias']['n']==224
    assert report['stats']['all_nine']['coverage']==[14,15,15]
    assert report['stats']['legal']['actions']==[124,131,22,15]
    assert report['changed']==report['n']==763 and not report['advance']


def test_interior_and_signed_projection():
    a = np.zeros((3,19))
    a[:,8] = [1,-1,1]
    a[:,18] = 1
    pre = np.zeros((3,9))
    pre[:,7] = 1
    pre[2,0] = .08
    out = s.motion(dict(approach=a,pre=pre,exit=np.zeros((3,5))))
    np.testing.assert_array_equal(out['face'],[True,True,False])
    np.testing.assert_allclose(out['normal'],-2.185)
    np.testing.assert_allclose(out['speed'],1)
