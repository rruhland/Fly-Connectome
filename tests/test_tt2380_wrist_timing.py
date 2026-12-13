import sys

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2383_revisit_audit as B
from scripts.experimental.tt4_transfer_trial import _read
sys.setrecursionlimit(limit)

V = B.V


def test_fresh_lead_and_adaptation():
    s = V.report()
    assert s==_read(V.ROOT/'summary.json')
    V.A.check(s)
    assert s['target'] and s['adapt'] and not s['lead'] and not s['learned']
    assert sum(r['ticks'] for r in s['rows'])==10770
    assert [r['count'] for r in s['rows'] if r['role']=='table']==[35,38,35,38]
    assert [r['count'] for r in s['rows'] if r['role']=='three']==[34,38,35,38]
    assert [r['count'] for r in s['rows'] if r['role']=='frozen']==[9,39,34,26]
    assert s['rows'][-2]['count']==18 and s['rows'][-2]['awards']==37
    assert s['stats']['three']['mae']<s['stats']['table']['mae']<s['stats']['zero']['mae']
    assert all(r['gap']>.0024 for r in s['rows'])


def test_interleaved_wrist_revisits():
    s = B.report()
    assert s==_read(B.ROOT/'summary.json')
    V.A.check(s)
    assert [g['returns'] for g in s['games']]==[3,3,6,20]
    assert [r['count'] for r in s['rows']]==[34,3,19,38,34,21,38,38]
    assert not s['benefit'] and s['stats']['reset']['five'] is None
    assert s['stats']['carry']['mae']>s['stats']['reset']['mae']
    for c,r in zip(s['rows'][::2],s['rows'][1::2],strict=True):
        assert c['key']==r['key'] and c['rise']>r['rise']>120.
