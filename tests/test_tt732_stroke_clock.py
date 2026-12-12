import numpy as np
from scripts.experimental import tt732_stroke_clock as C


def test_shift_moves_time_without_changing_crossing():
    x = np.array([.07, -1.03, 1., .3, -2.8, 1.1])
    n = C.delay(x)
    assert n == 4
    y = C.transport(x,n)
    assert C.delay(y) == 0
    assert abs(C.remaining(y)+n-C.remaining(x)) < 1.e-10
    np.testing.assert_allclose(C.transport(x,C.remaining(x)), C.transport(y,C.remaining(y)))
    assert C.delay([0.,-.7,1.,0.,-1.,0.])==6


def test_distinguish_waiting_from_optical_shift():
    def case(*legal):
        return {'results':[dict(legal=v) for v in legal]}
    rows = [case(False,False,True,True)]*5
    assert C.stats(rows)['advance']==[False,False,True,False]
    rows.append(case(False,False,False,True))
    assert C.stats(rows)['advance'][-1]
    rows.extend([case(True,True,True,False)]*2)
    assert not C.stats(rows)['advance'][-1]
