from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,_limit))
from scripts.experimental import tt2055_policy_audit as J, tt2061_switch_audit as B
sys.setrecursionlimit(_limit)
F,Q,L,S,G = J.F,J.F.Q,J.F.Q.L,J.F.S,J.F.G


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_groups_and_public_feedback():
    check(_read(G.PLAN))
    s = _read(G.ROOT/'summary.json')
    assert s==G.report() and not s['passed']
    rows,x,y,n = G.load()
    assert n==204 and len(rows)==346 and y.shape==(346,62)
    assert not {r['launch'] for r in rows[:n]}&{r['launch'] for r in rows[n:]}
    g = G.groups(y[:133])
    np.testing.assert_allclose(g.sum(1),1)
    assert not g[1:,0].any() and g[0,0]==1
    for i,j in enumerate(s['results']['133']['online']['actions'],n):
        y[i,np.arange(y.shape[1])!=j] ^= True
    actor = G.Credit(x[:133],y[:133],'online')
    assert G.trial(actor,x[n:],y[n:])['actions']==s['results']['133']['online']['actions']


def test_practice_reconstruction():
    check(_read(L.PLAN))
    s = _read(L.ROOT/'summary.json')
    assert s['data']==_hash(L.DATA) and s['protocol']==_hash(L.PLAN)
    assert s['wins']==[50,78,83,86,86,89]
    m,perm = S.models()
    x,z,y = L.get_base()
    np.testing.assert_array_equal(m['records'][0,:,0,0],y)
    center = np.broadcast_to(z,(len(x),10))
    rng = np.random.default_rng(L.SEED)
    for scale,obs in zip(L.SCALES,m['records'],strict=True):
        dz = rng.normal(0,scale,(len(x),8,10))
        target = L.update(center,np.concatenate((np.zeros_like(center[:,None]),dz,-dz),axis=1),obs)
        motor = L.fit(x,target)
        center = L.infer(x,motor)
    for k in motor:
        np.testing.assert_allclose(motor[k],m[k],atol=1.e-12)
    assert np.allclose(m['base'],perm['base'])
    check(_read(S.PLAN))
    d = _read(S.ROOT/'summary.json')
    assert d==S.report() and d['passed'] and not d['passed_selector']
    assert d['direct']['learned']['wins']==84


def test_second_practice_transfer():
    check(_read(Q.PLAN))
    s = _read(Q.ROOT/'summary.json')
    assert s==Q.report() and not any(s[k] for k in ('transfer','quality','retention'))
    _,x,y,n = G.load()
    with np.load(Q.DATA) as d:
        records = iter(d['records'])
        def replay(batch):
            assert batch.shape==(71,68,10)
            return next(records).transpose(0,2,1,3).reshape(71,3,68)
        model,_ = Q.learn(x,n,replay)
        np.testing.assert_allclose(model,d['z'],atol=1.e-12)
        assert d['records'][0,:,0,0,0].sum()==36
        with np.load(F.BANK) as bank:
            np.testing.assert_array_equal(bank['x'],x[133:n])
            np.testing.assert_array_equal(bank['y'][:,0],y[133:n,0])
            np.testing.assert_array_equal(bank['y'][:,1],d['records'][0,:,0,0,0])
            np.testing.assert_array_equal(bank['motor_x'],x[:133])


def test_bounce_and_table_reissue():
    s = _read(B.ROOT/'summary.json')
    check(s)
    assert s==B.report() and s['retained'] and not s['benefit']
    rows = s['runs']['carry']['rows']
    assert [r['count'] for r in rows]==[14,14,2,14]
    assert [r['trials'] for r in rows]==[13,26,35,49]
    assert sum(r['table_ticks'] for r in rows)==1081
    assert all(d['ten']==3 for d in s['runs'].values())


def test_fresh_selector_feedback():
    from scripts.experimental import tt2058_changed_awards as M
    for mode in F.MODES:
        check(_read(F.ROOT/mode/'protocol.json'))
    s = _read(J.ROOT/'summary.json')
    check(s)
    assert s==J.report() and not s['passed'] and not s['practice']['passed']
    assert s['net']['prior']==2 and s['net']['frozen']==-3 and s['practice']['net']==2
    assert sum(v['commands'] for v in s['summary'].values())==21034
    long = _read(F.ROOT/'online/fixed-02.json.gz')
    assert long['returns']==10 and [p['opening_count'] for p in long['points']]==[0,2,4]
    assert [p['reason'] for p in long['points']]==['opponent_miss','opponent_miss','arm_fault']
    trace = _read(M.ROOT/'summary.json')
    check(trace)
    assert trace==M.report()
    assert [r['launch'] for r in trace['effects']]==[4539,14535,12592]
    assert all(not z['reversed'] for r in trace['effects'] for z in r['factors'] if z['pivot'])


def test_reactive_wide_defense():
    from scripts.experimental import tt2057_wide_guard as Z
    for m in (Z,Z.G):
        s = _read(m.ROOT/'summary.json')
        check(s)
    rows = _read(Z.ROOT/'summary.json')['rows']
    assert [r['launch'] for r in rows if r['actual']]==[7267,7889,4537]
    for r in rows:
        if r['actual'] is None:
            continue
        events = r['events']
        assert r['actual']['cad_clearance_m']>0
        sep = next(e for e in events if e.get('collider')=='rival_racket')
        assert any(e['kind']=='legal_return' and e['side']==-1 and e['time']>sep['time'] for e in events)
        np.testing.assert_allclose([sep[k] for k in ('ball','velocity','spin')],
                                   r['note']['departure'],rtol=0,atol=1.e-7)
