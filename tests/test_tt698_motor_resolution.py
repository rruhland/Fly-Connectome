import numpy as np

from scripts.experimental import tt698_motor_resolution as M


def test_targets_span_exact_endpoints_and_overshoot():
    v = M.drives({"original":[2.,-1.],"target":[1.,1.]})
    np.testing.assert_allclose(v[[0,2,5,-1]],[[2.,-1.],[1.5,0.],[1.,1.],[.75,1.5]])


def test_resolution_requires_retaining_both_close_variants():
    z = np.zeros((12,len(M.FRACTIONS),3))
    z[:,2:,1:] = 1.
    z[10:,:,1:] = 1.
    assert M.summarize(z)["resolution"]=="coarse"
    z[:5,2] = 0.
    assert M.summarize(z)["resolution"]=="intermediate"
    z[0,4,2] = .9
    z[1,6,2] = .9
    r = M.summarize(z)
    assert r["tiny_preserved"]==8 and r["resolution"]=="fine"
