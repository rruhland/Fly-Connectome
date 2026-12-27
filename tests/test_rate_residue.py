import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import rate_residue as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_rounding_controls_and_expiry():
    d = read(study.ROOT/'results.json.gz')
    assert study.base.src.pins(list(map(Path,d['pins']))) == d['pins']
    for r,b in zip(d['rows'],read(study.SOURCE)['rows'],strict=True):
        assert r['pitch'][:4] == b['pitch'][:4]
        for name in ('phases','high_phases'):
            np.testing.assert_array_equal(np.asarray(r[name])[:,:4],np.asarray(b[name])[:,:4])
        if r['start'] is None:
            assert all(a==r['pitch'][0] for a in r['pitch'])
        assert np.max(abs(np.diff(r['pitch'],axis=1))) <= 8
    assert d['stats']['error'][6] < d['stats']['error'][0]


def test_excluded_motivation():
    d = read(study.ROOT/'results.json.gz')
    example, = [r for r in d['extra'] if r['seed']==175806]
    assert example['first'] == [None,2,2,2,7]
    assert example['hits'] == example['strong'] == [0,2,0,0,0]
    assert d['other']['n']==11
    assert d['other']['hits']==[15]*5
