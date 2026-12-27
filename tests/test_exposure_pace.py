import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import exposure_pace as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_ordinal_clock_preserves_gaps_and_rejects_duplicates():
    p = study.Pace()
    p.add(None)
    for j in [0,1,3,4]:
        p.add(dict(t=j/30,y=.1,z=.1,vz=1.))
    assert p.n == [0,1,3,4]
    np.testing.assert_allclose(p.times(),np.array(p.n)/30,atol=1e-14)
    with pytest.raises(ValueError):
        p.add(dict(t=4/30,y=.1,z=.1,vz=1.))
    p.add(dict(t=5/30,y=.1,z=.1,vz=2.))
    assert len(p.arc)==1 and p.corrections() is None


def test_causal_reconstruction():
    d = read(study.ROOT/'results.json.gz')
    assert study.base.src.pins(list(map(Path,d['pins']))) == d['pins']
    panel, f, row = next(study.study.streams([]))
    m = d['rows'][0]['info']
    assert study.observe(row['trace'][:m['i']]) is None
    earlier = study.observe(row['trace'][:m['i']+1])
    np.testing.assert_allclose(earlier['dt'],m['dt'])
    assert earlier['matched']
    a = d['stats']['all']
    assert a['revisions']==a['matched']==152
    e = np.array([r['error'] for r in d['rows'] if r['error'] is not None])
    assert len(e)==150
    np.testing.assert_allclose(e[:,3]+e[:,4]-e[:,0],e[:,1])
    np.testing.assert_allclose(e[:,5]+e[:,1],2*e[:,0])
    np.testing.assert_allclose(abs(e).mean(0),a['error']['mae'])
