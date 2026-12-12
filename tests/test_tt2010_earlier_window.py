from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(_limit,5000))
from scripts.experimental import tt2014_native_reuse as V, tt2015_switch_coverage as M
sys.setrecursionlimit(_limit)
C,J = V.C,V.J
E,F = J.E,C.F


def check(p):
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())


def test_timed_goals_and_public_trigger():
    check(_read(E.PLAN))
    s = _read(J.ROOT/'summary.json')
    check(s)
    assert s==J.report()
    assert len(s['absent'])==17 and not s['errors']
    assert [r['later']['covered'] for r in s['results'].values()]==[8,16,16]
    assert not s['timing_pass']
    rows,data,_,_,_,_,keep = J.load()
    assert keep.sum()==203
    assert all(E.eligible(r['x']) and r['offset']<0 for r in data if r.get('match'))


def test_missing_programs_and_teacher():
    check(_read(F.PLAN))
    s = F.report()
    assert s==_read(F.ROOT/'summary.json') and not s['passed']
    check(s)
    check(_read(C.PLAN))
    a = C.report()
    check(a)
    assert a==_read(C.ROOT/'summary.json') and not a['passed']
    rows,x,y,new,source = C.load()
    assert len(source)==13 and max(source)<C.W.N
    assert len(a['new'])==4 and a['reused']==9
    target = np.hstack([y,new])
    credit = a['results']['expanded']['online']
    for i,k in enumerate(credit['actions'],C.W.N):
        target[i,:k] ^= True
        target[i,k+1:] ^= True
    assert C.S.evaluate(x,target,'online',C.W.N)['actions']==credit['actions']


def test_physical_reissue_and_change_patterns():
    v = V.report()
    check(v)
    assert v==_read(V.ROOT/'summary.json')
    assert v['verified']==9 and v['unique']==6 and v['error']<1.e-7
    s = M.report()
    check(s)
    assert s==_read(M.ROOT/'summary.json')
    assert s['stats']['all']==[87,51,56,57,67,71,72]
    assert s['stats']['repeated']==[11,3,5,6,7,9,10]
    assert sum((r['projected'][1]<1 or r['v']['depth']>=1.1) and
               not r['outcomes'][-1] for r in s['rows'])==11
