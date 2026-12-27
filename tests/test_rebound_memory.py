import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import rebound_memory_score as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_early_class_never_changes_recall_before_receipt():
    x = np.zeros((7,35))
    b = np.ones((7,6))
    bank = np.stack([np.full((6,5),k) for k in range(3)])
    e = dict(cut=6,r=dict(start=3))
    short,long = [study.programs(e,x,b,bank,0,k) for k in (0,1)]
    np.testing.assert_array_equal(short[:6,:3],long[:6,:3])
    assert not np.array_equal(short[6,:3],long[6,:3])
    assert np.array_equal(long[2],long[4])
    assert np.array_equal(short[2],short[6])
    assert np.array_equal(short[0],x)


def test_only_completed_observations_update_memory():
    d = read(study.ROOT/'results.json.gz')
    assert study.base.src.pins(list(map(Path,d['pins'])))==d['pins']
    last = None
    for r in d['rows']:
        if not r['offer']:
            last = None
        assert last==r['past']
        if last is None:
            assert r['pitch'][1]==r['pitch'][2]==r['pitch'][3]
        else:
            assert r['pitch'][2]==r['pitch'][4+last]
        assert r['pitch'][0][:r['cut']]==r['pitch'][1][:r['cut']]
        if r['now'] is not None:
            last = r['now']
    assert d['stats']['repeat']['n']==10 and d['stats']['switch']['n']==46
