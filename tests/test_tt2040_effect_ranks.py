from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,_limit))
from scripts.experimental import tt2043_learn_relevance as S, tt2045_lift_audit as J
sys.setrecursionlimit(_limit)
A,E,L = S.A,S.A.E,J.R
R = E.R


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_practice_alignment_and_contact_features():
    check(_read(R.PLAN))
    rows,x,y,n = A.load()
    assert (len(rows),n,y.shape)==(315,204,(315,62))
    assert {r['launch'] for r in rows[:n]}.isdisjoint(r['launch'] for r in rows[n:])
    xx,features,groups = R.training()
    np.testing.assert_array_equal(groups,[r['launch'] for r in rows[:133]])
    np.testing.assert_array_equal(xx,x[:133])
    np.testing.assert_array_equal(features[:,:,0],y[:133])
    with np.load(L.BANK) as bank:
        np.testing.assert_array_equal(bank['x'],xx)
        np.testing.assert_array_equal(bank['y'],y[:133])
    assert _read(R.ROOT/'summary.json')==R.report()


def test_practice_controls_and_information():
    check(_read(E.PLAN))
    check(_read(S.PLAN))
    a = _read(A.ROOT/'summary.json')
    check(a)
    assert a==A.report() and not a['passed']
    s = _read(S.ROOT/'summary.json')
    assert s==S.report() and not s['passed']
    _,x,y,n = A.load()
    expected = a['results']['old']['all']
    assert expected['all']['total']==74
    # Hide every unchosen outcome. Only feedback for the issued action matters.
    for i,j in enumerate(expected['actions'],n):
        y[i,np.arange(y.shape[1])!=j] ^= True
    with np.load(L.BANK) as bank:
        actor = L.Credit(bank['x'],bank['y'],'online')
    assert A.evaluate(actor,x,y,n)['actions']==expected['actions']


def test_native_commands_and_carry():
    from scripts.experimental import tt2047_carry_effects as M
    for mode in L.L.MODES:
        check(_read(L.ROOT/mode/'protocol.json'))
    s = _read(J.ROOT/'summary.json')
    check(s)
    assert s==J.report() and not s['passed']
    assert s['net']==dict(frozen=0,prior=0,cold=6)
    assert sum(d['commands'] for d in s['summary'].values())==18424
    assert all(d['rate']==1 and d['stats']['zeros']==0 for d in s['summary'].values())
    assert s['summary']['online']['bounce']['repeated']==[10,16]
    trace = _read(M.ROOT/'summary.json')
    check(trace)
    assert M.report()==trace
    gain, = [r for r in trace['rows'] if r['matched']==[True,False]]
    loss, = [r for r in trace['rows'] if r['matched']==[False,True]]
    assert gain['launch']==10954 and all(12 in v for v in gain['erase'])
    assert loss['launch']==15016 and loss['erase']==[[4]]


def test_rising_phase_replay():
    from scripts.experimental import tt2046_phase_margin as F
    for mode in F.ROLES:
        path = F.ROOT/mode
        check(_read(path/'protocol.json'))
        cuts = _read(path/'summary.json')
        assert not cuts['errors'] and cuts['protocol']==_hash(path/'protocol.json')
        assert cuts['fixture']==_hash(path/'physical.npz')
        s = F.report(mode)
        assert s==_read(F.ROOT/'results.json')[mode]
        assert s['losses']==12 and s['stable_save']<=s['rise_save']<=s['saved']<=s['with_shifts']
        if mode=='online':
            assert s['used']==16 and s['legal']==8
