import numpy as np
from scripts.continual import rally_pursuit as policy, rally_pursuit_score as audit


def test_blind_before_inward():
    step = np.full(5,.08666666666666667)
    for reserve in (True,False):
        t,off,first,side = policy.early([None]*8,step,reserve)
        assert first is None and side==0 and (t[:,0]==0).all() and off[0]==0
        assert (abs(t)<=.8).all()


def test_causal_join():
    base = np.random.default_rng(1).uniform(-.8,.8,(46,5))
    off = np.array([.35,.1,-.2,.15,-.04])
    step = np.full(5,.08666666666666667)
    u = policy.join(base,off,step)
    assert np.max(abs(u))<=.8
    for i in range(1,len(base)):
        np.testing.assert_array_equal(u[:i],policy.join(base[:i],off,step))
    np.testing.assert_allclose(u.sum(0)*step+off,base.sum(0)*step,atol=1e-10)


def test_native_pilot():
    a = audit.evaluate()
    assert len(a["rows"])==8
    assert all(r["informed"] and r["sign"] for r in a["rows"])
    assert sum(r["raised_join"]["hit"] for r in a["rows"])==6
    assert not any(r["raised_join"]["wins"][0] for r in a["rows"])
    assert 100<a["median"]["error_mrad"][0]<110
