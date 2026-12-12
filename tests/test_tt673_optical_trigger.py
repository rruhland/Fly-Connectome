import numpy as np
from scripts.experimental import tt673_optical_trigger as T


def test_trigger_uses_first_inward_packet_after_minimum_delay():
    h = [dict(x=[0.,-1.41,1.,0.,-3.,0.]) for _ in range(12)]
    h[4] = dict(x=None)
    h[5] = dict(x=[0.,-1.4,1.,0.,3.,0.])
    h[6] = dict(x=[0.,-.9,1.,0.,-3.,0.])
    assert np.isinf(T.remaining(None))
    assert T.trigger(h,0)==7
    assert T.trigger(h[:7],0) is None


def test_slow_cut_only_classifies_finite_forward_time():
    h = [dict(x=None)]*25
    assert not T.slow(h)
    h[24] = dict(x=[0.,-1.,1.,0.,-3.,0.])
    assert T.slow(h)
