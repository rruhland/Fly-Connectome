from pathlib import Path
import numpy as np
from scripts.experimental import tt879_margin_calibration as A, tt880_adaptive_envelope as B
from scripts.experimental import tt881_late_fidelity as C, tt882_slow_tempo as T
from scripts.experimental.tt4_transfer_trial import _read,_hash


def summary(m):
    s = _read(m.ROOT/'summary.json')
    assert s['protocol']==_hash(m.PLAN)
    assert all(_hash(Path(f))==v for f,v in _read(m.PLAN)['pins'].items())
    return s


def test_actual_award_learning():
    s = summary(A)
    assert s['rows']==_hash(A.ROOT/'rows.json.gz') and not s['learned']
    rows = _read(A.ROOT/'rows.json.gz')
    table = A.Risk()
    for r in rows:
        action,physical,carry = table.read(r['margins'])
        assert r['action']==action and r['risk']['carry']==carry and r['risk']['physical']==physical
        table.update(r['margins'],r['legal'])
    assert table.count.sum()==s['total']==3550
    test = [r for r in rows if r['game']>=0 and r['position']<30]
    for name in A.ROLES:
        assert s['results'][name]==A.score(test,name)
        assert not s['results'][name]['response']


def test_tolerance_and_later_sync():
    s,t = summary(B),summary(C)
    assert B.R.stats(s['rows'])==s['stats'] and not s['advance']
    assert s['rescued']==3 and s['stats']['legal']==[115,121,122,122,108]
    assert not t['stats']['advance']
    for a,b in zip(s['rows'],t['rows'],strict=True):
        assert all(a[k]==b[k] for k in ('i','j','k','paid')) and a['grades'][0]==b['old']
        if b['contact'] is not None and b['contact']<=12:
            assert b['new'] is None
    assert t['stats']['rejects']==[9,11] and t['stats']['misses']==[2,2]


def test_tempo_transfer():
    s = summary(T)
    a = sum(r['cross'] for r in s['fit'])/sum(r['norm'] for r in s['fit'])
    assert a==s['tempo'] and len(s['fit'])==15
    assert not s['advance'] and s['stats']==B.R.stats(s['rows'])
    assert s['stats']['n']==53 and s['stats']['legal']==[41,36,40]
    d = np.arange(50).reshape(10,5)
    np.testing.assert_array_equal(d,T.warp(d,5.5,0.))
    np.testing.assert_array_equal(d[5],T.warp(d,5.,a)[5])
