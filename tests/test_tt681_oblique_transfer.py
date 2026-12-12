import numpy as np
from scripts.experimental import tt681_oblique_transfer as T


def test_receipts_outside_region_keep_original_drive_even_with_new_memory():
    class Head:
        def __init__(self,value):
            self.value = value
        def predict(self,k):
            return np.full(50,self.value,dtype=float)
    policy = T.Policy.__new__(T.Policy)
    policy.heads = dict(prior=Head(3.),change=Head(1.))
    for vx in (-.5,0.,.5):
        np.testing.assert_array_equal(policy.drive(None,vx,"change"),3.)
    np.testing.assert_array_equal(policy.drive(None,.501,"change"),4.)


def test_promotion_requires_retaining_paid_movements():
    a = np.zeros((20,5,3))
    a[:10,:,1] = 1.
    a[:12,1,1:] = 1.
    assert T.evaluate(a,T.ROLES,"practice")["selected"]=="append"
    a[:2,1,1:] = 0.
    a[12:14,1,1:] = 1.
    assert not T.evaluate(a,T.ROLES,"practice")["advance"]
