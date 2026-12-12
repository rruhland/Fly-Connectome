from pathlib import Path
import sys

import numpy as np

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(4000,limit))
from scripts.experimental import tt1932_phase_audit as audit
from scripts.experimental.tt4_transfer_trial import _read, _hash
sys.setrecursionlimit(limit)

T = audit.T
B = T.B


def test_public_reference_curve_mirrors_and_obeys_limits():
    step = np.full(5,.08)
    center = np.array([0,0,0,0,B.CENTER])
    limits = np.stack([step,center-1,center+1])
    path = np.tile(center,(32,1))
    path[:,0] = np.linspace(-2,2,len(path))
    tick = dict(ref=center)
    z = T.proposals()
    np.testing.assert_array_equal(z[1:65],-z[65:])
    left,right = [T.drive(tick,limits,s,8.,path,z) for s in [1,-1]]
    np.testing.assert_allclose(left,right*[-1,1,1,1,-1],atol=1.e-12)
    assert np.max(abs(left))<=.8
    assert np.max(abs(np.cumsum(left*step,axis=1)))<=1.+1.e-12


def test_disjoint_bank_and_identical_flights():
    source = _read(B.ROOT/'summary.json')
    assert source['bank']==_hash(B.BANK)
    ref = _read(T.S.ROOT/'summary.json')['rows']
    with np.load(B.BANK) as bank:
        assert len(bank['key'])==source['n']
        for k in ['launch','release']:
            assert set(bank[k]).isdisjoint(r[k] for r in ref)
            assert {r[k] for r in ref[:T.N]}.isdisjoint(r[k] for r in ref[T.N:])
    assert all(_hash(Path(k))==v for k,v in source['pins'].items())


def test_training_only_and_paired_audit():
    result = _read(T.ROOT/'summary.json')
    report = _read(audit.ROOT/'summary.json')
    assert result['protocol']==_hash(T.PLAN)
    for p in [_read(T.PLAN),report]:
        assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    rows = result['rows']
    assert [r['prefix'] for r in rows]==[r['prefix'] for r in _read(T.S.ROOT/'summary.json')['rows']]
    assert result['score']==T.stats(np.array([r['paid'] for r in rows[T.N:]]))
    with np.load(T.ROOT/'results.npz') as f:
        x,y = f['keys'],f['legal']
        assert result['train']==T.stats(y[:T.N])
        assert result['later']==T.stats(y[T.N:])
        assert y.shape==(85,130)
        checks = audit.audit(x,y,rows)
        assert checks=={k:report[k] for k in checks}
        y[T.N:] = ~y[T.N:]
        assert audit.matched(x,y)[0].tolist()==report['picks']


def test_independent_check():
    from scripts.experimental import tt1933_phase_check as check
    p = _read(check.PLAN)
    s = _read(check.ROOT/'summary.json')
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    assert _hash(check.PLAN)==s['protocol']
    rows = [r for r in _read(check.C.ROOT/'summary.json')['rows'] if r['family']!='other']
    assert [r['prefix'] for r in s['rows']]==[r['prefix'] for r in rows]
    ref = _read(T.S.ROOT/'summary.json')['rows']
    with np.load(B.BANK) as bank:
        for k in ['launch','release']:
            assert (set(bank[k])|{r[k] for r in ref}).isdisjoint(r[k] for r in s['rows'])
    y = np.array([r['legal'] for r in s['rows']])
    assert s['result']==T.stats(y)
    np.testing.assert_array_equal(y[:,0],[r['paid'] for r in rows])
