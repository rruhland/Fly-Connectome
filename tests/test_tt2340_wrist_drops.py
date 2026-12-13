import sys

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2345_fresh_audit as V
from scripts.experimental.tt4_transfer_trial import _read
sys.setrecursionlimit(limit)

A,B = V.A,V.F.B


def test_wrist_error_and_handle_warning():
    s = _read(A.ROOT/'summary.json')
    A.check(s)
    A.check(_read(A.W.PLAN))
    assert A.stats(s['rows'])=={k:s[k] for k in ('scores','frames','passed')}
    assert not s['passed'] and s['frames']==3507
    assert all(r['mm']['cross']<r['mm']['reset'] for r in s['rows'])
    assert [r['ten'] for r in s['scores'].values()]==[5,5]
    forecasts = [c for r in s['rows'] for c in r['depth'] if c['forecast_mm'][1] is not None]
    for kind,n,warn in ((True,4,4),(False,178,1)):
        sub = [c['forecast_mm'][1] for c in forecasts if c['handle']==kind]
        assert len(sub)==n and sum(z< -30 for z in sub)==warn
    for r in s['rows']:
        d = _read(A.source(r['key'],r['role']))
        assert B.count(d['trial'])==r['count']
        if r['key']=='AD':
            assert r['count']==0 and r['rise']<40 and d['trial']['score']==14


def test_slide_prefix_and_preservation():
    s = B.report()
    assert s==_read(B.ROOT/'summary.json')
    assert s['passed'] and s['gains']==['AF'] and not s['losses'] and s['cap']==7
    assert [r['slide'] for r in s['rows']]==[13,14,13,0,14,13,14,9]
    assert [r['first'] for r in s['rows'] if r['key'] in ('AF','AH')]==[48,133]
    assert s['rows'][-1]['collider']=='learner_handle'


def test_fresh_adaptation_and_retention():
    s = V.report()
    assert s==_read(V.ROOT/'summary.json')
    assert s['passed'] and s['benefit']==dict(adapt=True,slide=False,response=False)
    assert [g['returns'] for g in s['games']]==[1,1,1,3]
    assert sum(r['ticks'] for r in s['rows'])==4685
    assert [len(s['stats'][k]['ten']) for k in V.F.ROLES]==[4,4,2,4,1]
    assert [r['count'] for r in s['rows'] if r['role']=='slide']==[13,15,13,14]
    assert s['stats']['assumed']['mae']<s['stats']['slide']['mae']<s['stats']['cold']['mae']
    assert all(r['gap']>.0024 for r in s['rows'])


def test_long_continuation():
    from scripts.experimental import tt2347_long_audit as H
    s = H.report()
    assert s==_read(H.ROOT/'summary.json') and s['winner']=='assumed'
    assert [r['count'] for r in s['rows'] if r['role']=='assumed']==[34,39,35,38]
    assert [r['count'] for r in s['rows'] if r['role']=='slide']==[26,39,35,38]
    assert all(r['count']==r['awards']>=r['prior'] for r in s['rows'])
    assert sum(r['ticks']==720 for r in s['rows'])==7


def test_motor_timing_and_adaptation_controls():
    from scripts.experimental import tt2349_transfer_audit as T
    s = T.report()
    assert s==_read(T.ROOT/'summary.json')
    assert all(v['loss_of_two'] for v in s['stats'].values())
    assert [r['count'] for r in s['rows'] if r['role']=='zero']==[34,38,4,18]
    assert [r['count'] for r in s['rows'] if r['role']=='frozen']==[6,11,28,22]
    assert s['rows'][-2]['awards']==37 and s['rows'][-2]['reason'] is None
    assert s['stats']['frozen']['cap']==0
