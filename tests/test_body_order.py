import gzip
import json
import numpy as np

from scripts.continual import body_order as job


def test_latest_is_not_blended():
    reader = job.Latest('last')
    reader.bank = [(0,np.ones(24)),(1,np.full(24,2.))]
    reader.begin()
    np.testing.assert_array_equal(reader.read(np.zeros(3)),np.full(3,6.))
    assert reader.weights[-1]==[0.,0.,1.]


def test_crossed_prior_balance():
    d = json.loads(gzip.decompress((job.ROOT/'results.json.gz').read_bytes()))
    assert d['verified']==96 and len(d['rows'])==384
    for k in ('0','1'):
        for m in job.MODES:
            t = d['stats'][k][m]
            assert t['same']['hits']-t['different']['hits']==t['gains']-t['losses']
            if m in ('fixed','local'):
                assert t['same']==t['different']
    for r in d['rows']:
        last = r['table']['latest']
        assert r['arm']==r['layout'][r['offer']//2]
        if last['weights']:
            assert np.all(np.array(last['weights'])[:,-1]==1.)
