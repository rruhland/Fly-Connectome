import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import second_revision as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_second_change_needed_and_terms_are_causal():
    request = dict(time=1.6,incoming=-1.4)
    frames = [dict(effect=dict(request=request,n=n),obs=dict(now=1.)) for n in (0,1,2)]
    assert study.cue(frames[:2]) is None
    z = study.cue(frames)
    assert z['at']==2
    np.testing.assert_allclose(z['h'],3.)
    w = np.ones((1,*study.DIM))
    x = np.ones((6,35))
    assert np.array_equal(study.rates(x,None,w),x[None])
    y = study.rates(x,z,w)[0]
    np.testing.assert_array_equal(y[:2],x[:2])
    np.testing.assert_array_equal(y[:,:2],x[:,:2])
    assert y[2,2]>x[2,2]


def test_later_panel_and_original_controls():
    d = read(study.ROOT/'results.json.gz')
    fit = json.loads(study.FIT.read_bytes())
    assert fit['n']==72 and fit['eligible']==67
    assert study.base.src.pins(list(map(Path,d['pins'])))==d['pins']
    old = read(study.previous.ROOT/'results.json.gz')['rows']
    for r,o in zip(d['rows'],old[72:],strict=True):
        assert (r['seed'],r['panel'])==(o['seed'],o['panel'])
        for i,j in ((0,0),(3,2)):
            assert r['pitch'][i]==o['pitch'][j]
            assert r['hits'][i]==o['hits'][j]
        assert all(q is None or q>=0 for q in r['first'])
        if r['cue'] is None:
            assert all(q is None for q in r['first'])
        assert (r['hits'][0]>0)==(r['hits'][1]>0)
    assert d['stats']['eligible']==83
