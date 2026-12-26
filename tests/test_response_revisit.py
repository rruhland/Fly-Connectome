import gzip
import json
import numpy as np

from scripts.continual import response_revisit as job


def test_step_exchange_involution_and_static():
    p = np.arange(1.,121.)
    out = job.exchange(p)
    assert np.allclose(job.exchange(out),p)
    assert np.array_equal(out[39:58:9],p[39:58:9])
    assert not np.allclose(p[31:39],out[31:39])


def test_growing_bank_and_timing():
    m = job.Memory('address')
    m.begin()
    m.read(np.zeros(3))
    m.accept(np.ones(3))
    assert m.finish(0)['errors']==[]
    m.begin()
    m.read(np.zeros(3))
    m.accept(np.ones(3))
    assert m.weights[0]==[.5,.5]
    forecast = m.prediction.copy()
    m.read(np.ones(3))
    np.testing.assert_allclose(m.errors[-1],abs(forecast-1))
    assert len(m.bank)==1


def test_earlier_exposures_only():
    d = json.loads(gzip.decompress((job.ROOT/'results.json.gz').read_bytes()))
    assert len(d['rows'])==96
    for r in d['rows']:
        for m,x in r['table'].items():
            assert all(k<r['offer'] for k in x['keys'])
            if m=='delete' and r['offer']>=4:
                assert all(k>=2 for k in x['keys'])
            if r['active']:
                np.testing.assert_allclose(np.sum(x['weights'],axis=1),1)
    assert all(sum(len(t['errors']) for t in m['rows'][10:])==197 for m in d['desk'].values())
