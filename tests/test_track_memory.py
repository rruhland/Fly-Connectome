import numpy as np
import pytest
from scripts.continual import track_memory as memory,track_memory_score as score


@pytest.mark.parametrize('second',[9,13])
def test_gaps_and_reversals_independently_cut_evidence(second):
    w = np.zeros((49,4))
    w[:,3] = -9.
    for mode in memory.ROLES:
        m = memory.Limited(w,mode)
        for tick,a in [(1,-6.),(second,-12.)]:
            for j in range(4):
                t = j/30
                m.update(tick+2*j,[0.,0.,1.+.5*a*t*t,0.,0.,float(tick==9)],0.)
        assert m.breaks==[5,second+4]
        b = [row[2] for row in m.trace]
        if mode=='early':
            assert b[0]>0 and b[1]==b[2]==b[3]
        if mode=='late':
            assert b[0]==b[1]==0. and b[3]<b[2]<0
        if mode=='erase':
            assert b[1]>b[0]>0
            np.testing.assert_allclose(b[:2],np.negative(b[2:]))


def test_gain_cannot_come_from_one_regime_or_one_case():
    def passes(d):
        return score.measure([dict(a=dict(flights=n),b=dict(flights=0),gravity=g)
                              for n,g in zip(d,[.78,.78,1.22,1.22])],'a','b')['passed']
    assert passes([1,0,1,1])
    assert not passes([1,2,0,0])
    assert not passes([3,-2,1,0])
