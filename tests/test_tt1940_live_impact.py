from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(_limit,5000))
from scripts.experimental import tt1944_practice_audit as A, tt1946_native_timing as N
sys.setrecursionlimit(_limit)
M,T = A.M,N.T
C,L = M.C,M.C.L


def check_pins(s):
    assert all(_hash(Path(k))==h for k,h in s['pins'].items())


def test_program_and_fresh_streaks():
    fit = L.fit()
    assert not L.program(None,fit['reward']).any()
    decks = []
    for role in L.ROLES:
        p = _read(L.ROOT/role/'protocol.json')
        check_pins(p)
        decks.append(p['deck'])
        np.testing.assert_array_equal(fit[role],p['fixed'])
    assert decks[0]==decks[1]==decks[2]
    s = _read(C.B.ROOT/'summary.json')
    check_pins(s)
    assert s==C.B.report()
    assert s['net']==dict(mean=0,reward=2)
    assert not any(s['passed'].values())
    assert [s['summary'][k]['stats']['total'] for k in L.ROLES]==[26,22,34]
    assert sum(v['commands'] for v in s['summary'].values())==12448
    for edits in s['changes'].values():
        assert len(edits)==11 and all(r['matched'] and r['j']==6 for r in edits)
    game = _read(L.ROOT/'reward/fixed-01.json.gz')
    p,q = game['points']
    assert p['reason']=='opponent_miss' and q['reason']=='arm_fault'
    assert p['closing_count']==q['opening_count']==4 and game['returns']==5


def test_paired_native_interventions():
    check_pins(_read(C.PLAN))
    s = _read(C.ROOT/'comparison.json')
    assert s['audit']==_hash(C.B.ROOT/'summary.json')
    assert s['practice']==_hash(C.ROOT/'practice.json')
    assert _read(C.ROOT/'practice.json')['data']==_hash(C.ROOT/'effects.npz')
    with np.load(C.ROOT/'effects.npz') as f:
        y = f['legal']
        assert y.shape==(19,38)
        np.testing.assert_array_equal(y[:,27],y.any(1))
        for k,i in zip(L.ROLES,[0,37,27]):
            result = s['stats'][k]
            assert result['legal']==y[:,i].sum()
            assert len(result['matched'])==(0 if not i else 11)
            assert all(r['practice']==r['live'] and r['error']<1.e-7 for r in result['matched'])


def test_teacher_feedback():
    check_pins(_read(M.PLAN))
    s = _read(A.ROOT/'summary.json')
    check_pins(s)
    assert s==A.report() and not s['advance']
    assert s['possible']==6 and s['original_faults']['8']['adaptive']==5
    with np.load(M.DATA) as f:
        for r,y in zip(s['rows'],f['legal'][:,1:],strict=True):
            for policy in r['acts'].values():
                ids = policy['tried']
                assert len(ids)==len(set(ids))<=16 and not y[ids[:-1]].any()
                assert policy['first']==(len(ids) if y[ids[-1]] else None)
    assert A.chance(10,1,5)==.5


def test_timing_witness():
    check_pins(_read(T.PLAN))
    s = _read(N.ROOT/'summary.json')
    check_pins(s)
    assert s==N.report() and s['max_error']<1.e-7
    for r in N.lessons():
        assert r['launch'] not in r['sources']
        for k in T.ROLES:
            z = r[k]
            paid = np.flatnonzero(z['legal'])
            assert z['first']==(paid[0]+1 if len(paid) else None)
            assert z['paid']==bool(len(paid))


def test_disjoint_lesson_reuse():
    from scripts.experimental import tt1948_reuse_witness as V
    R = V.L
    check_pins(_read(R.PLAN))
    s = _read(R.ROOT/'summary.json')
    assert s['protocol']==_hash(R.PLAN) and s['data']==_hash(R.DATA)
    for key in ('launch','release'):
        assert {r[key] for r in s['sources']}.isdisjoint(r[key] for r in s['rows'])
    with np.load(R.DATA) as d:
        y = d['y']
        assert y.shape==(55,19) and y[:,0].sum()==31
        assert len(np.unique(d['z'],axis=0))==13
        np.testing.assert_array_equal(np.sort(d['expanded'],axis=1),
                                      np.tile(np.arange(1,14),(55,1)))
        a = R.report(y,{k:d[k] for k in ('old','expanded','cold')})
        assert a['stats']==s['stats'] and a['advance']==s['advance']
        assert [a['stats'][k]['five']['saved'] for k in ('old','expanded','cold')]==[4,10,2]
    witness = _read(V.ROOT/'summary.json')
    check_pins(witness)
    assert witness==V.report() and witness['verified']==10
    assert witness['first']==6 and witness['novel']==6 and witness['max_error']<1.e-7
