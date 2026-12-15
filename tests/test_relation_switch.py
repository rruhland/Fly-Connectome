import numpy as np
from scripts.continual import relation_switch as m,relation_score as s


def test_learn_both_directions():
    x = m.Filter('share')
    assert x.early()==0
    for sign in (0,1):
        for b in [0,0,1,0,1,1,1,0]*2:
            x.write(b,sign^b,True)
            assert min(x.weight)>=.02-1e-10
            np.testing.assert_allclose(x.weight.sum(),1.)
        for b in (0,1):
            assert x.late(b)==2*b+(sign^b)


def test_matched_schedules():
    for mode in ('stable','independent','reversed'):
        seq = np.stack([s.draw(2970,0,15,.5,mode,p,q) for p in (0,1) for q in (0,1)])
        assert np.all(np.sort(seq,axis=0)==np.arange(4)[:,None])


def test_pinned_replay():
    a = s.report()
    b = s._read(s.ROOT/'results.json')
    a.pop('cpu')
    b.pop('cpu')
    assert a==b
