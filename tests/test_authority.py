import numpy as np
from scripts.continual import authority as a, authority_score as score


def test_angular_sum_and_wrist_equivalence():
    x = a.probes(np.array([0,.3,.04,-.34,0]))
    np.testing.assert_allclose(x.sum(1),0.,atol=1.e-10)
    np.testing.assert_array_equal(x[:,3],[0.,-.34,-.34])
    assert x[2,1]==0.


def test_clock_uses_completed_reference_and_excludes_any_contact():
    with np.load(a.DATA) as f:
        d = dict(f)
    k,q,r,ok = score.sample(d)
    assert ok.all()
    np.testing.assert_array_equal(q[0],d['encoder'][0,:,k[0]-1])
    np.testing.assert_array_equal(r[0],d['reference'][0,:,k[0]-1])
    d['approach'][0,2,[0,18]] = [k[0]/60,1.]
    d['encoder'][1,1,k[1]-1,0] = np.nan
    np.testing.assert_array_equal(score.sample(d)[-1],np.arange(len(k))>=2)


def test_matched_results():
    assert score.report()==a.read(a.ROOT/'results.json')
