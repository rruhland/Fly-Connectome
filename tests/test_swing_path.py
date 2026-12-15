import numpy as np
from scripts.continual import swing_path as j,swing_path_score as score


def test_path_mirror_and_reach_bounds():
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    path = np.zeros((1,33,5))
    path[:,1:,:] = .2
    goals = np.zeros((1,11))
    goals[:,10] = 16
    ref = np.zeros(5)
    left,right = [j.path_motion(ref,limits,path,np.array([16.]),goals,[s]) for s in (-1,1)]
    assert abs(left).max()<=.8
    np.testing.assert_allclose(left,right*[-1,1,1,1,-1])
    np.testing.assert_allclose(np.cumsum(left[0]*.1,axis=0)[-1],.2)


def test_paired_results():
    r = score.report()
    assert r==j._read(j.ROOT/'results.json')
    assert not r['advance'] and r['changed']==1098
    assert r['groups']['both']['reliable']['combined']['gained']==[21]
