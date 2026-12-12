from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _read,_hash

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2135_delayed_transfer as F
sys.setrecursionlimit(limit)
A,P,R,H,S = F.A,F.P,F.R,F.H,F.P.S


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_camera_labels():
    check(_read(H.PLAN))
    s = _read(H.ROOT/'summary.json')
    assert s==H.report() and s['passed']==[4,6]
    with np.load(H.DATA) as d:
        y,x = d['labels'],d['packets']
    assert np.nanmin(y[:,-1])>max(H.OFFSETS)
    first,second = [np.stack([H.estimate(t[i],H.OFFSETS[i]) for t in x]) for i in (0,1)]
    pred = H.correct(first,second,y[:,:6])
    y[31:] = np.nan
    np.testing.assert_array_equal(pred,H.correct(first,second,y[:,:6]))


def test_pulse_control():
    check(_read(R.PLAN))
    s = _read(R.ROOT/'summary.json')
    assert s==R.report() and not s['passed']
    with np.load(R.DATA) as d:
        for u in d['moves']:
            batch = R.variants(u)
            assert abs(batch).max()<=.8
            for j,z in zip(R.OFFSETS,batch[1:].reshape(len(R.OFFSETS),-1,32,5),strict=True):
                assert (z[:,:j]==u[:j]).all()
                assert (z[:,j+3:]==u[j+3:]).all()
    assert s['rows']['6']['shift']>50 and s['rows']['13']['shift']<1


def test_relearn_finish():
    for mod in (S,P,A):
        check(_read(mod.PLAN))
        s = _read(mod.ROOT/'summary.json')
        assert mod.report()==s
        if 'pins' in s:
            check(s)
    assert S.report()['stats']['reference']['latest']==0
    assert P.report()['stats']['all']==dict(early=[38,22],late=[38,18])
    assert not A.report()['passed']
    with np.load(A.BANK) as model:
        for k,v in A.fit().items():
            np.testing.assert_allclose(model[k],v,atol=1.e-12)


def test_public_delayed_inference():
    check(_read(F.PLAN))
    s = _read(F.ROOT/'summary.json')
    check(s)
    assert s==F.report() and not s['passed'] and not s['late']
    with np.load(A.K.G.LIMITS) as f:
        limits = f['limits']
    optics = R.B.Z.E.bank()[2]
    with np.load(A.BANK) as f:
        prep = dict(f)
    samples = {}
    for folder in (R.B.C.ROOT/'3',R.B.Z.ROOT):
        for r in _read(folder/'summary.json')['rows']:
            p = _read(Path(r['f']))['points'][r['point']]
            w = p['windows'][r['leg']]
            if R.B.C.alert(w):
                samples[r['prefix']] = w
    assert len(samples)==18
    with np.load(R.DATA) as f:
        traces = f['trace']
    for name,mod in zip(F.PREFIXES,(P,A),strict=True):
        rows = _read(mod.ROOT/'summary.json')['rows']
        with np.load(F.ROOT/f'{name}.npz') as d:
            fits = F.models(d['keys'][:31],d['params'],d['goals'],d['indices'])
            for i,r in enumerate(rows[31:]):
                w = samples[r['prefix']]
                t = w['ticks'][0]
                q,eta = A.K.predict(t['x'],optics)
                body = traces[i+31].copy()
                if mod is P:
                    prefix = R.baseline(t,limits,optics)[:A.J]
                else:
                    prefix,_ = A.prepare(t,limits,prep,optics)
                    body[:A.J+1,6:16] = r['body']
                ref = A.prefix_goals(t,limits,prefix)[-1]
                keys = F.features(t,w['ticks'][A.J]['x'],body)
                np.testing.assert_allclose(keys,d['keys'][31+i],atol=1.e-10)
                base = A.finish(prefix,ref,limits,q,eta,np.zeros(10))[0]
                actions = [base]
                for j,group in enumerate(fits):
                    for x,model in zip(keys,group,strict=True):
                        val = A.L.infer(x,model)[0]
                        actions.append(F.decode(t,limits,base,eta,val) if j else
                                       A.finish(prefix,ref,limits,q,eta,val)[0])
                np.testing.assert_allclose(actions,d['moves'][i],atol=1.e-10)


def test_rebound_commitments():
    from scripts.experimental import tt2141_rebound_audit as audit
    check(_read(audit.R.ROOT/'online/protocol.json'))
    s = _read(audit.ROOT/'summary.json')
    check(s)
    assert s==audit.report() and not s['passed']
    assert len(s['rows'])==s['summary']['answered']==s['summary']['stats']['total']==22
    assert s['opportunities']==dict(available=14,reachable=1)
    assert s['total']['fallback']==4 and s['total']['switched']==1
    assert len(s['large'])==1 and not s['large'][0]['paid']


def test_shared_motor():
    from scripts.experimental import tt2150_shared_finish as shared
    check(_read(shared.PLAN))
    s = _read(shared.ROOT/'summary.json')
    check(s)
    assert shared.report()==s and not s['passed']
    assert not s['prior_gain'] and not s['feedback_gain']
    assert s['stats']['both']['total']==1
    with np.load(shared.ROOT/'both.npz') as d,np.load(shared.ROOT/'wins.npz') as e:
        np.testing.assert_array_equal(d['center'],e['center'])


def test_shadow_reach():
    from scripts.experimental import tt2142_rebound_support as shadow
    check(_read(shadow.PLAN))
    s = _read(shadow.ROOT/'summary.json')
    check(s)
    assert shadow.report()==s and not s['passed']
    assert s['rejected']==374 and s['geometry']==56
    assert s['high_geometry']==3 and s['timed_high']==0
