import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import landing_exchange as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_diagonals_match_public_coupled_grades():
    d = read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    records = [r for a in range(0,24,4) for r in read(study.study.ROOT/f'check-{a}.json.gz')['rows']]
    for row,ref in zip(d['rows'],records,strict=True):
        assert len(row)==4
        for j,owner in enumerate(row):
            k = owner['owner']
            assert k==study.ACTORS[j]
            assert owner['first'][1] is None
            for key in ('phases','high_phases'):
                np.testing.assert_array_equal(np.array(owner[key])[:,j],ref[k][key])
        assert len({tuple(r['hits'][:4]) for r in row})==1


def test_nominal_height_and_threshold_are_distinct():
    d = json.loads((study.ROOT/'visible.json').read_bytes())
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    for r in d['rows']:
        assert r['active']['counts']['height']==r['prior']['counts']['height']
        for k in study.study.MODES:
            a = r[k]
            assert list(a['counts'].values())==sorted(a['counts'].values(),reverse=True)
            assert a['counts']['contacts']==len(a['evidence'])
            assert all(v>50 and y>=45 for v,y in a['evidence'][:a['counts']['powers']])
    s = d['stats']['all']
    assert s['active']['powers']['total']==36 and s['prior']['powers']['total']==32
    assert s['prior']['height']['total']==39
