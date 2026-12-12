from pathlib import Path
import sys

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2203_descent_audit as V
from scripts.experimental.tt4_transfer_trial import _hash,_read
sys.setrecursionlimit(limit)


def test_single_component():
    s = V.A.report()
    assert s==_read(V.A.ROOT/'summary.json')
    assert all(_hash(Path(k))==v for k,v in s['pins'].items())
    assert not s['passed'] and s['retained'] and not any(s['benefit'].values())
    runs = s['runs']
    assert [runs[r]['ten'] for r in V.C.ROLES]==[2,3,2,1,3]
    assert runs['gravity']['rows'][2]['count']==3 and runs['gravity']['rows'][2]['all_awards']==6
    assert sum(t['table_ticks'] for t in runs['carry']['rows'])==1081
    for key in ['response','gravity']:
        for r,b in zip(runs[key]['rows'][1:],runs[key]['rows'][:-1],strict=True):
            scalar = 'e' if key=='response' else 'g'
            assert r['initial'][scalar]==b['final'][scalar]
            assert r['initial']['trials']==0


def test_first_flight():
    s = V.report()
    assert s==_read(V.ROOT/'summary.json')
    assert all(_hash(Path(k))==v for k,v in s['pins'].items())
    assert len(s['rows'])==8 and s['early']['gravity']<s['reset']['gravity']
    assert not s['passed'] and s['early']['ten']==[3,2] and s['reset']['ten']==[2,3]
    assert all(r['lead']>=1 and r['change']>=r['j'] for r in s['rows'])
