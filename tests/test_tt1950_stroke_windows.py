from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,_limit))
from scripts.experimental import tt1954_case_memory as C
sys.setrecursionlimit(_limit)
A,L,W,S = C.A,C.L,C.W,C.L.S


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_training_and_decision_times():
    check(_read(W.PLAN))
    rows,d = W.load()
    assert d['legal'].shape==(188,2,14)
    np.testing.assert_array_equal(d['legal'][:,0,0],d['legal'][:,1,0])
    for name in ['launch','release']:
        assert {r[name] for r in rows[:W.N]}.isdisjoint(r[name] for r in rows[W.N:])
        assert {r[name] for r in rows}.isdisjoint(r[name] for r in _read(W.L.ROOT/'summary.json')['sources'])
    with np.load(W.L.DATA) as f:
        np.testing.assert_array_equal(d['legal'][W.N:,0],f['y'][:,:14])
    with np.load(L.BANK) as f:
        np.testing.assert_array_equal(f['x'],d['onset'][:W.N])
        np.testing.assert_array_equal(f['y'],d['legal'][:W.N,0])
    check(_read(S.PLAN))
    s = _read(S.ROOT/'summary.json')
    assert s==S.report()
    assert s['results']['onset']['passed'] and not s['results']['moving']['passed']


def test_single_outcome_feedback():
    _,d = W.load()
    y = d['legal'][:,0].astype(bool)
    x = d['onset']
    s = S.evaluate(x,y,'online',W.N)
    assert s['saved']==5 and s['lost']==0
    # The future availability of every unchosen stroke is hidden.
    for j,k in enumerate(s['actions'],W.N):
        z = y[j,k]
        y[j] = ~y[j]
        y[j,k] = z
    assert S.evaluate(x,y,'online',W.N)['actions']==s['actions']


def test_public_replay_and_matched_starts():
    for mode in L.MODES:
        check(_read(L.ROOT/mode/'protocol.json'))
    s = _read(A.ROOT/'summary.json')
    check(s)
    assert s==A.report() and not s['passed']
    assert s['net']==dict(prior=0,cold=6,frozen=-1)
    assert sum(r['commands'] for r in s['summary'].values())==17606
    assert all(v['stats']['zeros']==0 for v in s['summary'].values())
    g = _read(L.ROOT/'online/fixed-05.json.gz')
    p,q = g['points']
    assert p['closing_count']==q['opening_count'] and p['reason']=='opponent_miss'
    assert q['closing_count']==g['returns']==9 and q['reason']=='arm_fault'


def test_credit_reconstruction():
    s = _read(C.ROOT/'summary.json')
    check(s)
    assert s==C.report()
    wins = [r for r in s['historical']['changed'] if r['paid']==[True,False]]
    assert [r['index'] for r in wins]==[17,25]
    assert {r['prior_win'] for r in wins[1]['pivot']}=={True,False}
    v = s['live']
    assert v['records'][28]['launch']==9601
    assert [r['index'] for r in v['changed'][-1]['pivot']]==[0,20]
