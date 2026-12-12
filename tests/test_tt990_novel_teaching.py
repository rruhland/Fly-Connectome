from pathlib import Path

import numpy as np

from scripts.experimental import tt991_novel_transfer as T
from scripts.experimental.tt4_transfer_trial import _read,_hash
from scripts.experimental.tt19_view_full_game import digest_json


def test_teacher_and_transfer_separation():
    H = T.H
    s = _read(H.ROOT/'summary.json')
    p = _read(H.PLAN)
    assert s['protocol']==_hash(H.PLAN)
    paid,seen = [],set()
    for i,c in enumerate(p['jobs']):
        assert _hash(H.path(i))==s['files'][i]
        z = _read(H.path(i))
        assert z['case']==c
        assert z['replay']['commands']==digest_json(z['tape'])
        seen.add(c['id'])
        if not c['paid'] and z['replay']['legal']:
            paid.append(str(H.path(i)))
    plan = _read(T.PLAN)
    assert len(paid)==9 and paid==plan['lessons']
    for b in plan['jobs']:
        pt = _read(Path(b['f']))['points'][b['j']]
        assert pt['card']['id'] not in seen
        for c in b['cases']:
            assert T.project(pt['windows'][c['k']]).tolist()==c['key']
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())


def test_transfer_timing_and_coverage():
    x = np.eye(5)
    np.testing.assert_array_equal(T.align(x,0),x)
    np.testing.assert_array_equal(T.align(x,1),np.vstack([x[1:],np.zeros((1,5))]))
    s = _read(T.ROOT/'summary.json')
    assert s['protocol']==_hash(T.PLAN)
    rows = []
    for i,h in enumerate(s['files']):
        assert _hash(T.path(i))==h
        rows.extend(_read(T.path(i))['rows'])
    assert len(rows)==53 and sum(r['paid'] for r in rows)==30
    assert sum(r['paid']==r['prior'] for r in rows)==s['stats']['agreement']
    for key in range(3):
        assert sum(any(r['offers'][key]) and not r['paid'] for r in rows)==s['stats']['ceiling']['saved'][key]
