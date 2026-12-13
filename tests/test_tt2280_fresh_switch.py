from pathlib import Path
import sys

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2291_relative_audit as R
from scripts.experimental.tt4_transfer_trial import _read,_hash
sys.setrecursionlimit(limit)
T = R.study.T
A,H = T.A,T.history


def check(doc):
    assert all(_hash(Path(f))==v for f,v in doc['pins'].items())


def test_new_panels():
    taken = set()
    for p in [R.J.Z.ROOT/'online/protocol.json',A.ROOT/'online/protocol.json',
              R.ROOT/'relative/online/protocol.json']:
        ids = set(_read(p)['deck']['fingerprints'].values())
        assert len(ids)==28 and ids.isdisjoint(taken)
        taken.update(ids)
    for role in R.study.ROLES:
        root,mode,_ = R.study.role_info(role)
        check(_read(root/mode/'protocol.json'))


def test_fresh_switches():
    s = A.report()
    check(s)
    assert s==_read(A.ROOT/'summary.json')
    assert not s['learning'] and not s['partner']
    p = s['panels']['online']
    assert all(not panel['attempts'] for panel in s['panels'].values())
    assert p['bounce']['multi']==[3,13] and p['bounce']['repeated']==[0,3]
    assert p['summary']['answered']==18 and p['summary']['rate']==1.
    assert sum(x['summary']['commands'] for x in s['panels'].values())==13002
    assert s['net']==dict(prior=1,cold=0,frozen=-1)
    changed, = s['paired']['frozen']
    assert changed['launch']==4921 and changed['paid']==[False,True]


def test_threshold_and_advantage():
    s = H.report()
    check(s)
    assert s==_read(H.ROOT/'summary.json')
    row, = s['panels'][A.ROOT.name]['changes']
    assert row['launch']==4921 and row['relative']==row['frozen']!=row['online']
    assert row['values'][0]+.05<row['values'][1]<.35<row['initial'][1]
    pivot, = [r for r in row['factors'] if r['pivot']]
    assert pivot['launch']==5981 and pivot['leg']==2 and not pivot['paid']
    check(_read(T.PLAN))
    d = T.report()
    assert d==_read(T.ROOT/'summary.json') and d['passed']
    assert d['matched']['matched'] and len(d['matched']['decisions'])==19
    assert d['transfer']['original']['total']==83
    assert d['transfer']['relative']['total']==94
    assert d['transfer']['relative_frozen']['total']==89
    wins = d['transfer']['relative']['rewards']
    for role,expected in [('original',18),('relative_frozen',26)]:
        other = d['transfer'][role]['rewards']
        assert next(i for i,(a,b) in enumerate(zip(wins,other,strict=True),1) if a>b)==expected


def test_memory_and_order():
    from scripts.experimental import tt2293_order_check as O
    check(_read(O.PLAN))
    check(_read(O.S.PLAN))
    span = O.S.report()
    assert span==_read(O.S.ROOT/'summary.json') and span['span'] and span['complementary']
    assert span['totals']==dict(carry=94,short=89,wins=92,losses=88,frozen=89,cold=87)
    out = O.report()
    assert out==_read(O.ROOT/'summary.json') and not out['span'] and not out['complementary']
    assert out['groups']==59 and out['stats']['cold']['wins']==27
    assert out['stats']['wins']['mean_gain']<0


def test_live_relative():
    s = R.report()
    check(s)
    assert s==_read(R.ROOT/'summary.json')
    assert s['net']==dict(frozen=0,cold=1,original=0)
    assert not any(s['credit'].values())
    assert sum(x['summary']['commands'] for x in s['panels'].values())==13245
    p = s['panels']['online']
    assert p['failures']==[[10,1,11911]] and p['summary']['answered']==18
    assert p['bounce']['repeated']==[2,6] and p['bounce']['deep']==[1,6]
    assert p['groups']['qualified_drop']['won']==2 and p['groups']['qualified_drop']['n']==5
