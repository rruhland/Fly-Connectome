import numpy as np
from scripts.continual import heading_context as h


def test_heading_requires_five_packets():
    z = [0,[.2,-.33,1.,-.6,3.,2.]]
    assert np.isnan(h.heading([z]*4))
    assert abs(h.heading([z]*5))<1.e-10


def test_recognize_then_reverse_without_cue():
    x = np.array([0.,1.05,.2,0.,-4.,0.])
    m = h.Context('simple')
    assert m.bias==0.
    for shift in (1,-1,0):
        for _ in range(4):
            r = m.choose(x,1)
            m.feedback(x,r,.30*(r+shift),True)
        np.testing.assert_allclose(m.bias,.30*shift)
        np.testing.assert_allclose(m.p.sum(),1.)


def test_reconstruct_and_check_ceiling():
    out,t = h.report()
    stored = h._read(h.ROOT/'results.json')
    assert all(stored[k]==v for k,v in out.items())
    assert all(h.digest(k)==v for k,v in stored['pins'].items())
    with np.load(h.ROOT/'choices.npz') as f:
        np.testing.assert_array_equal(t,f['trace'])
    assert (t[:,:,:,:,h.ROLES.index('cold'),:3,0]==[1,-1,0]).all()
    for stream in out['streams']:
        ceiling = stream['limits']
        assert ceiling['shared']<=ceiling['separate']
        for role in h.ROLES:
            assert stream['blocks']['shifted'][role]['target']<=ceiling['separate']
