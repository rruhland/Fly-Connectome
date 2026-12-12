import numpy as np
from scripts.experimental import tt705_late_bounce as T


def test_gravity_only_before_bounce():
    assert T.remaining([0.,0.,1.,0.,-4.,1.])==0.
    t = 5./60.
    x = [0.,0.,.78+2.*t+4.905*t*t,0.,-4.,-2.]
    np.testing.assert_allclose(T.remaining(x),5.)


def test_low_prevalence_fails_even_at_perfect_precision():
    rows = [dict(ticks=5.,bounce=5,fault=True)]*5+[dict(ticks=0.,bounce=-1,fault=False)]*100
    assert not T.summarize(rows)["passes"]
    assert T.summarize(rows+[rows[0]])["passes"]
