import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import pace_action as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_revised_law_equals_independent_features():
    b = study.base
    w = np.array(json.loads(b.run.BASE.read_bytes())['models']['free']['w'])
    e = next(study.common.episodes([]))[0]
    x = study.motor(e,w,[0.,.008])
    j = e['cut']-e['r']['start']
    assert j>0
    np.testing.assert_array_equal(x[0,:j],x[1,:j])
    ratio = e['ratio']
    h = e['frames'][j]['choice']['originalH'] + .008*30
    law = b.fit.prior
    extra = law.basis(np.array([h]),law.LATE)@law.repertoire()[1][95 if ratio>.71 else 0]
    for z in (-.25,.5):
        a = b.run.fit.input_vector(h,e['speed'],.45+.32*z,ratio,e['origin'],ratio!=.55)
        np.testing.assert_allclose(x[1,j,2::11]+z*x[1,j,3::11],a@w.ravel()+extra)


def test_first_change_is_causal_and_previous_baselines_match():
    d = read(study.ROOT/'results.json.gz')
    assert study.base.src.pins(list(map(Path,d['pins']))) == d['pins']
    old = read(study.common.ROOT/'results.json.gz')
    for r,a in zip(d['rows'],old['rows'],strict=True):
        assert r['pitch'][0] == a['pitch'][0] and r['pitch'][8] == a['pitch'][2]
        for j,k in enumerate(r['first']):
            if not r['offer'] or j//4 in (0,2):
                assert k is None or k>=0
        assert r['hits']==r['phases'][6]
