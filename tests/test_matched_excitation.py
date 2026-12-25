from itertools import product
import json

import numpy as np

from scripts.continual import matched_excitation as study


def test_projection_is_nearest_under_integer_budget():
    seq = (4,-3,2)
    target = np.array(seq)*np.sqrt(10/29)
    def loss(v):
        return np.sum((target-v)**2)
    actual = study.axis(seq,10)
    best = min(loss(v) for v in product(range(-3,4),repeat=3) if np.dot(v,v)==10)
    assert np.dot(actual,actual)==10 and loss(actual)==best


def test_same_amplitudes_per_pair_and_per_axis():
    data,_ = study.prior.inputs(set())
    def square(v):
        u = np.array(v)[:,:study.ACTIVE]/study.COUNT
        return (np.diff(u,axis=1,prepend=np.zeros((len(u),1,3)))**2).sum(1)
    sources = data['sources']
    matched = study.match(sources,0)
    target = np.minimum(square(sources['table']),square(sources['bounce']))
    for v in matched.values():
        np.testing.assert_array_equal(target,square(v))
    report = json.loads((study.ROOT/'results.json').read_text())
    assert len(report['rotations'])==8
    for r in report['rotations']:
        assert r['motion']['table']['rms_deg']==r['motion']['bounce']['rms_deg']
        d = r['summary']['early']['versus_bounce']
        assert d['table_other']['wins']==d['bounce_other']['wins']==d['fixed']['losses']==11
