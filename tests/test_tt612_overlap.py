import numpy as np
from scripts.experimental.tt612_overlap import Control, H


class Forecast:
    def query(self,key):
        return np.repeat(np.arange(1,H+1).reshape(-1,1)*.1,5,axis=1)


def test_align_future_predictions_to_their_actual_issue_tick():
    feedback = Control(Forecast(),True)
    single = Control(Forecast(),False)
    x = np.array([0.,-1.,1.,0.,-4.,0.])
    u = np.zeros(6)
    args = (u,u,np.ones(6),-np.ones(6),np.ones(6),u,u)
    for tick in range(7):
        # The current forecast's first value is averaged with earlier horizons.
        v = feedback(None,x,*args)
        np.testing.assert_allclose(v[:5],.025*(1+min(tick+1,H)))
        np.testing.assert_allclose(single(None,x,*args)[:5],.05)
    assert feedback(None,None,*args) is u
    np.testing.assert_allclose(feedback(None,x,*args)[:5],.05)


def test_predictions_are_anchored_in_the_issuing_posture_and_expire():
    feedback = Control(Forecast(),True)
    x = np.array([0.,-1.,1.,0.,-4.,0.])
    u = np.zeros(6)
    for i in range(20):
        q = np.full(6,.1*i)
        v = feedback(None,x,q,q,np.ones(6),-np.full(6,3.),np.full(6,3.),u,u)
        np.testing.assert_allclose(v[:5],.05)
    assert feedback(None,x,q,q,np.ones(6),-np.ones(6),np.ones(6),u,u) is u
