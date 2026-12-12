from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash, _read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(4000,_limit))
from scripts.experimental import tt1882_shared_impact as T
sys.setrecursionlimit(_limit)
I,U = T.I,T.U


def test_replay_and_pins():
    for m in (U,I,T):
        assert all(_hash(Path(k))==h for k,h in _read(m.PLAN)['pins'].items())
    rows,d = U.load()
    assert d['legal'].shape==(114,37)
    assert all(U.eligible(r['x']) and r['passes']<=5 for r in rows)
    assert max(max(r['check'][k] for k in ('exit','joints','incident')) for r in rows if r['check'])<1.e-7
    assert not U.eligible(None)
    np.testing.assert_allclose(U.params()[1:11],-U.params()[11:21])
    np.testing.assert_allclose(U.params()[21:29],-U.params()[29:])


def test_inverse_and_transfer():
    rows,d = U.load()
    x,v = I.coordinates(d)
    mask = T.targets(rows)
    for m in (I,T):
        s = _read(m.ROOT/'summary.json')
        assert s['protocol']==_hash(m.PLAN) and s['data']==_hash(m.DATA)
        with np.load(m.DATA) as z:
            if m is I:
                assert s['stats']==I.summarize(z)
                np.testing.assert_allclose(z['edits'],[I.inverse(x[i],v[i]) for i in np.flatnonzero(mask)])
                assert [r['scored'] for r in s['stats']]==[0,8,11,16,11,0,12]
            else:
                assert s['stats']==T.audit(rows,d,z)
                np.testing.assert_allclose(_read(m.PLAN)['edits'],T.lesson(rows[:54],{k:a[:54] for k,a in d.items()}))
                assert [r['prefix'] for r in s['rows']]==[r['prefix'] for r in rows[54:]]
