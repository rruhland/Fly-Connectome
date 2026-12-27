import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import strike_revision as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_binding_replaces_only_selected_rows():
    x = np.ones((1,3,35))
    study.bind(x,np.array([[-.4,.45,5.]]),slice(1,2))
    np.testing.assert_array_equal(x[:,[0,2]],1.)
    np.testing.assert_allclose(x[0,1,2::11],[-.5,1.,2.5])
    np.testing.assert_array_equal(x[0,1,3::11],0.)


def test_reissue_and_event_boundaries():
    d = read(study.ROOT/'results.json.gz')
    assert study.base.src.pins(list(map(Path,d['pins']))) == d['pins']
    assert len(d['rows']) == 160
    for r,old in zip(d['rows'],read(study.MOVES)['rows'],strict=True):
        assert r['pitch'][:4] == old['active']['pitch'][:2]+old['fixed']['pitch'][:2]
        cut = r['cut']
        for i in range(2):
            assert r['pitch'][i+4][:cut+1] == r['pitch'][i][:cut+1]
            assert r['pitch'][i+6][:cut] == r['pitch'][i+2][:cut]
            assert r['pitch'][i+8][:cut+1] == r['pitch'][i+6][:cut+1]
        if r['start'] is None:
            assert len(set(map(str,r['pitch']))) == 1
        assert r['hits'] == r['phases'][6]
        assert r['strong'] == np.min(r['high_phases'],axis=0).tolist()
