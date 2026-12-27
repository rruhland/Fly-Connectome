import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import strike_projection as study


def test_projection_action_and_independence():
    a, b = np.random.default_rng(15).normal(size=(2,24))
    v, m = study.split(a, b)[2:]
    np.testing.assert_allclose(v+m, a+b)
    np.testing.assert_allclose((v-a)@(m-a), 0, atol=1e-12)
    np.testing.assert_allclose((m-a).reshape(3,8)[:,:3].sum(1), 0, atol=1e-12)
    np.testing.assert_allclose((v-b).reshape(3,8)[:,:3].sum(1), 0, atol=1e-12)


def test_frozen_body_preserves_movement_and_contact():
    d = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    assert study.base.src.pins(list(map(Path, d['pins']))) == d['pins']
    assert len(d['rows']) == 160
    for r in d['rows']:
        f = r['fixed']
        for a,b in ((0,3),(1,2)):
            assert f['pitch'][a] == f['pitch'][b]
            for field in ('phases', 'high_phases'):
                assert all(x[a] == x[b] for x in f[field])
        assert r['active']['first'][3] != 0
