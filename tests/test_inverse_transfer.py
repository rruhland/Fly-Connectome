import numpy as np
from scripts.continual import inverse_transfer_score as result
from scripts.continual import inverse_transfer as job


def test_no_information_and_inverse_bound():
    rng = np.random.default_rng(7)
    X = np.ones((8,12))
    Y = rng.normal(size=(8,43))
    pred = job.estimate(np.ones(12),X,Y)
    np.testing.assert_allclose(pred,Y.mean(0))
    assert np.linalg.norm(job.step(pred[10:13]*100,pred[13:]))<=2.0000001
    for z in job.controls(pred,None):
        assert not np.any(z)


def test_reissue_cross_fit():
    d = result.report()
    assert d==job._read(job.ROOT/'results.json')
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    for k,pair in d['scores'].items():
        for a,b in zip(pair,d['scores']['base']):
            assert a['legal']==b['legal']+a['saved']-a['lost']
            assert a['stable']<=a['legal']<=a['hit']
