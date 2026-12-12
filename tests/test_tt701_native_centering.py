import numpy as np

from scripts.experimental import tt701_native_centering as M


def test_recovery_requires_retention_and_both_controls():
    ok = np.array([[1,1,0],[1,1,1]]+[[0,1,0]]*5,bool)
    assert M.stats(ok,ok[:,0])["advance"]
    assert not M.stats(np.c_[ok[:,:2],ok[:,1]],ok[:,0])["advance"]
    ok[:2,1] = False
    assert not M.stats(ok,ok[:,0])["advance"]
