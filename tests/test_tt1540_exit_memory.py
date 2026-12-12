from pathlib import Path
from collections import Counter
import numpy as np
from scripts.experimental import tt1542_committed_exit as V
from scripts.experimental.tt4_transfer_trial import _hash,_read
G,H = V.G,V.G.H


def test_full_transfer_cuts():
    s = _read(H.ROOT/'summary.json')
    assert s['protocol']==_hash(H.PLAN) and s['data']==_hash(H.DATA)
    with np.load(H.DATA) as f:
        assert len(f['state'])==len(f['received'])==40
    assert Counter(r['panel'] for r in s['rows'])=={'1502':15,'1507':25}
    assert len({r['prefix'] for r in s['rows']})==40
    assert sum(r['paid'] for r in s['rows'])==18
    for r in s['rows']:
        p = H.D.read(Path(r['f']))['points'][r['j']]
        assert r['k']>0 and p['credit'][r['k']]['legal']==r['paid']


def test_leave_out_and_physical_scores():
    s = _read(V.ROOT/'summary.json')
    assert s['protocol']==_hash(V.PLAN) and not s['passed']
    assert all(_hash(Path(f))==h for f,h in _read(V.PLAN)['pins'].items())
    rows = s['rows']
    assert G.report(rows)==(s['stats'],False)
    assert len({r['prefix'] for r in rows})==122
    assert [r['prefix'] for r in rows[82:]]==[r['prefix'] for r in _read(H.ROOT/'summary.json')['rows']]
    assert s['stats']['transfer']['legal']==[18,20,16,20,21,18,19,18,20,20,19,18]
    assert s['stats']['transfer']['lost'][4]==0
    a = next(t for t in rows[:82] if t['x'])
    for name in ['launch','release']:
        b = [dict(t,legal=[not z for z in t['legal']]) if t[name]==a[name] else t for t in rows[:82]]
        assert G.choose(b,a)==G.choose(rows[:82],a)
    assert all(len(set(t['legal']))==1 for t in rows if not t['x'])


def test_response_terms():
    # Synthetic public error packet with a nonzero lateral and depth residual.
    p = dict(z=[.08]+[0.]*17+[1.4,2.1,1.8],rel=[.08,0.,.03],
             x=[.31,-1.2,1.,0.,-3.8,0.],effect=np.eye(5),basis=np.eye(5)[:,None,:]*np.ones((1,10,1)))
    f,*_ = G.E.anticipate(p)
    model = np.zeros((len(f),5)),np.zeros((10,5))
    key,d = G.alternatives(p,model)
    assert len(key)==8 and d.shape==(9,10,5)
    assert np.all(d[0]==0.) and np.any(d[1])
    np.testing.assert_allclose(d[2],-d[1])
    np.testing.assert_allclose(d[4],1.6*d[1])


def test_late_response_and_opponent_replay():
    from scripts.experimental import tt1543_late_response as F, tt1545_deep_defense as C
    s = _read(F.ROOT/'summary.json')
    assert s['protocol']==_hash(F.PLAN) and not s['passed']
    with F.study():
        a,b = F.W.collect('prior')
        c,d = F.W.collect('fixed')
    assert (b,d)==(s['prior'],s['changed'])
    assert F.compare(a,c)==s['visits'] and s['net']==-1
    assert (b['stats']['total'],d['stats']['total'])==(29,30)
    assert b['answered']==d['answered']==29 and d['switches']['opening']==[13,13]
    assert c[7]['returns']==5 and [sum(x['legal'] for x in p['credit']) for p in c[7]['points']]==[4,1]
    w = _read(C.ROOT/'receipt.json.gz')
    assert all(_hash(Path(f))==h for f,h in w['pins'].items())
    r = w['row']
    assert r['launch']==8721 and r['before']==r['after']['stats'] and r['before']['answered']==3


def test_bounce_coverage():
    from scripts.experimental import tt1544_bounce_pressure as B
    s = _read(B.ROOT/'summary.json')
    assert _hash(B.PLAN)==s['protocol']
    f = B.ROOT/'rapid.json.gz'
    assert s['rapid']==_hash(f) and all(_hash(Path(k))==v for k,v in s['files'].items())
    rows = _read(f)
    z = B.stats(rows)
    assert z==s['panels']['rapid'] and z['deep']==z['no_line']==[0,4]
    assert all(r['line']==(r['v']['depth']<1.1) for r in rows)
    assert z['repeated']==[7,25] and z['deep_touches']==4
    assert all(not r['previous_multiple'] for r in rows if r['k']==1)


def test_early_warning_is_causal():
    from scripts.experimental import tt1546_early_alert as A
    s = _read(A.ROOT/'summary.json')
    assert s['protocol']==_hash(A.PLAN) and not s['passed']
    p = _read(A.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    d = A.data(p)
    train = d['mixed']+d['1451']
    for k in ('1502','1507','1543'):
        assert A.evaluate(train,d[k])==s['results'][k]
        train += d[k]
    # Replace current and future outcomes. No predictor may see them.
    z = d['1543']
    future = z[:8]+[dict(r,fault=1-r['fault']) for r in z[8:]]
    check = A.evaluate(train[:-len(z)],future)
    assert [r['scores'] for r in check['rows'][:9]]==[r['scores'] for r in s['results']['1543']['rows'][:9]]
    assert check['stats']['faults']!=s['results']['1543']['stats']['faults']
