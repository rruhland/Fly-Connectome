import numpy as np
from scripts.continual import local_write as s


def test_locality_of_outcome_and_posterior():
    c = np.ones((2,3,2))
    c[1] = 2.
    start = c.copy()
    weights = s.kernel(np.zeros((1,1)),np.array([[0.],[1.],[100.]]),1.)[0]
    s.write(c,0,False,weights)
    np.testing.assert_array_equal(c[:,:,1],start[:,:,1])
    assert c[1,0,0]==3. and 2<c[1,1,0]<3 and c[1,2,0]==2
    assert (c[0]==start[0]).all()
    s.write(c,0,True,weights)
    np.testing.assert_allclose(c[0]/c[1],.5)


def test_local_history_and_excluded_rewards():
    a,b = [s.prior.load(set(),k)[0] for k in (0,1)]
    order = np.arange(len(b['launch']))
    for role in ('local','global','pooled','wins','faults','cold','reset'):
        out = s.play(role,a,b,order)
        mutated = ~b['survived']
        mutated[order,out[0],4] = b['survived'][order,out[0],4]
        for u,v in zip(out,s.play(role,a,dict(b,survived=mutated),order),strict=True):
            np.testing.assert_array_equal(u,v)


def test_practice_only():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert not r['criteria']['advance']
    assert sum(v['local']['legal']['earned'] for v in r['original'].values())==4
    assert not any('/shots-2-' in k or '/shots-3-' in k for k in r['pins'])
