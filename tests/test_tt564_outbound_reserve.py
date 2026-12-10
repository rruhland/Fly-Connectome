import numpy as np
from scripts.experimental import tt564_outbound_reserve as T


def test_optical_window_two_even_observations_and_no_inbound_override():
    o=T.Window()
    x=np.array([0.,.35,.9,0.,3.,0.])
    assert not o.eligible(2,x)
    assert not o.eligible(3,x)
    assert o.eligible(4,x)
    assert o.eligible(5,x)
    assert not o.eligible(6,None)
    close=x.copy();close[1]=1.12
    assert not o.eligible(7,close)
    assert not o.eligible(8,x)


def test_two_opposite_body_actions_not_a_shifted_center():
    class AnalyticPublicMap:
        def predict(self,x):
            q=np.atleast_2d(x);a=q[:,3]
            return np.c_[q[:,:3]*.3,np.zeros(len(a)),-np.cos(a),np.sin(a)]
    r=np.zeros(6);bounds=np.ones(6)
    lo,ld,a0=T.vector(AnalyticPublicMap(),r,-T.THETA,-bounds,bounds)
    hi,hd,a1=T.vector(AnalyticPublicMap(),r,T.THETA,-bounds,bounds)
    assert ld<=.008 and hd<=.008
    assert a0<-.07 and a1>.07 and lo[3]<0<hi[3]
    assert np.allclose(lo[:3],r[:3]) and np.allclose(hi[:3],r[:3])
