import sys
from pathlib import Path

import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(limit, 5000))
from scripts.experimental import tt1911_early_arc as E
from scripts.experimental.tt4_transfer_trial import _hash, _read
sys.setrecursionlimit(limit)


def test_rotary_stroke_transfer():
    a = E.A
    summary = _read(a.ROOT/'summary.json')
    assert all(_hash(Path(k)) == h for k,h in summary['pins'].items())
    src = [a.S.load(j) for j in [0,1]]
    with np.load(a.ROOT/'effects.npz') as d:
        np.testing.assert_array_equal(a.programs(), d['bank'])
        assert d['prefix'].tolist() == [r['prefix'] for rows,_ in src for r in rows]
        y = d['legal']
        np.testing.assert_array_equal(y[:,0], np.concatenate([v['legal'][:,0] for _,v in src]))
        old = src[0][1]
        u = a.arc(d['x'][0], d['ref'][0], old['limits'], old['coef'], d['bank'])
        assert u.shape == (128,32,5) and np.max(abs(u)) <= .8
        pick = a.S.report(y[:18,1:],y[:18,0])['selected']+1
        assert pick == summary['stats']['best'] == 31
        assert y[:18,pick].sum() == 4 and y[18:,pick].sum() == 2
        assert y[18:,0].sum() == 5 and y.any(1).sum() == 23
        assert y[:,:33].any(1).sum() == 17


def test_early_transfer():
    protocol = E.ROOT/'protocol.json'
    assert all(_hash(Path(k)) == h for k,h in _read(protocol)['pins'].items())
    s = _read(E.ROOT/'summary.json')
    assert s['protocol'] == _hash(protocol)
    assert len(s['rows']) == 6
    for row in s['rows']:
        assert not row['paid'] and row['offset'] < 0
        for phase in ('onset','early'):
            assert len(row[phase]['legal']) <= row[phase]['touches'] <= 128


def test_posthoc_gate():
    from scripts.experimental import tt1912_low_candidate as C
    s = _read(C.ROOT/'summary.json')
    assert all(_hash(Path(k)) == h for k,h in s['pins'].items())
    assert C.report() == s['results']
    assert s['results']['original'] == dict(active=17,prior=6,new=8,lost=0)
    assert s['results']['tt1823']['saved'] == [4667,13687]
    assert C.direct(None,None,None,None) is None
