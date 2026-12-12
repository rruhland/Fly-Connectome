"""Public correction inputs and the two historical transfer checks."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1195_lateral_readiness as L, tt1196_left_transfer as F
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_projection_sign_and_public_only_correction():
    class Identity:
        def base(self,x,body):
            return None, None

        def edit(self,target,rates):
            return target

    q = np.array([0.,0.,0.,0.,-.72,0.])
    assert L.lateral(q)==0.
    for sign in (-1.,1.):
        x = [0.,-.4,1.,sign*1.6,-4.,0.]
        np.testing.assert_allclose(L.project(x),sign*.4)
        d = L.correction(Identity(),x,q,q,q)
        np.testing.assert_allclose(d,sign*np.array([-.11,0.,0.,0.,.099]))
        np.testing.assert_allclose(L.correction(Identity(),x,q,q,q,-1),-d)
    for x in (None,[.3,0.,1.,0.,2.,0.],[.1,0.,1.,0.,-4.,0.]):
        np.testing.assert_array_equal(L.correction(None,x,q,q,q),np.zeros((6,5)))


def test_full_pilot_hashes_awards_and_game_counts():
    for mod in (L,F):
        assert _hash(mod.PLAN)==_read(mod.ROOT/'summary.json')['protocol']
        assert all(_hash(Path(f))==h for f,h in _read(mod.PLAN)['pins'].items())
    p = _read(L.PLAN)
    s = _read(L.ROOT/'summary.json')
    assert _hash(L.ROWS)==s['rows']
    assert sum(v['0']['n'] for v in s['history'].values())==385
    assert not s['advance']
    for name,rows in _read(L.ROWS).items():
        expected = s['stats'][name]
        assert L.summarize(rows)==expected['wide']
        assert L.summarize([r for r in rows if r['lagged']])==expected['lagged']
        assert L.summarize([r for r in rows if (r['changes'] or 0)>=2])==expected['multiple']
        assert len(rows)=={'957':30,'969':54}[name]
        for f,h in p['groups'][name].items():
            assert _hash(Path(f))==h
            for pt in _read(Path(f))['points']:
                for r in rows:
                    if pt['card']['id']==r['launch']:
                        assert pt['credit'][r['leg']]['legal']==r['paid'][0]


def test_posthoc_transfer_is_distinct_and_prefix_selected():
    p = _read(F.PLAN)
    eligible = F.enroll(_read(L.PLAN)['groups']['994'])
    assert eligible==p['eligible']
    seen,selected = set(),[]
    for row in eligible:
        if row['launch'] not in seen:
            selected.append(row)
            seen.add(row['launch'])
    assert selected[:8]==p['selected']
    s = _read(F.ROOT/'summary.json')
    assert L.summarize(s['rows'])==s['stats']
    for r,c in zip(s['rows'],p['selected'],strict=True):
        assert (r['launch'],r['leg'])==(c['launch'],c['k'])
        pt = _read(Path(c['name']))['points'][c['j']]
        assert pt['credit'][c['k']]['legal']==r['paid'][0]
        assert r['side']<p['limit']
