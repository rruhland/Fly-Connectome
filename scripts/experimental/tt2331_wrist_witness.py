"""Require each selected wrist teacher win to earn a native return on reissue."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2330_wrist_opening as T
from .tt4_transfer_trial import _read,_write,_hash

ROOT,R,Q = T.ROOT,T.R,T.Q
METHODS = ('earlier','recorded')


def restore(r,p,limits,optics,mode):
    j = r['onset']
    t = dict(x=r['public'],q=r['q'],ref=r['ref'])
    assert t['x']==p['trace'][j]['estimates'][r['role']]
    noise = np.random.default_rng(T.SEED+r['index']).normal(size=(4,6,10))
    start = T.starts(t) if mode=='earlier' else np.vstack([np.zeros(10),noise[0,:5]])
    stream = iter(np.array(r['curves'][mode]).reshape(4,6,2))
    z,obs,idx = Q.practice(start,noise,lambda _:next(stream))
    np.testing.assert_array_equal(idx,r[mode]['choices'])
    if mode=='earlier':
        pose,eta = T.S.P.K.predict(t['x'],optics)
        assert eta==r['eta']
        u = T.S.P.T.motion(t['ref'],limits,pose,eta,z)
    else:
        u = T.perturb(T.D.tape(p,j),z)
        assert bool(obs[0,0])==r['paid']
    assert np.abs(u).max()<=.8+1.e-12
    np.testing.assert_allclose(u[idx[-1]],r[mode]['u'],atol=1.e-12)
    assert r[mode]['paid']==bool(obs[idx[-1],0])==bool(obs[:,0].any())
    return u[idx[-1]]


def native(a,p,r,mode,u):
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    j = r['onset']
    for step in range(240):
        if step==j:
            np.testing.assert_allclose(a.joints,r['q'],atol=1.e-10)
        v = (np.array(p['actions'][step]) if step<j else
             np.r_[u[step-j],0.] if step<j+len(u) else np.zeros(6))
        end,cap,info = R.C.O.advance(a,v)
        assert not cap
        for e in info['events']:
            if e['kind']=='legal_return' and e['side']==1 and step>=j:
                assert T.first_reply(a.events)==e
                sep = next(v for v in a.events if v.get('collider')=='learner_racket')
                delta = float(np.max(np.abs(np.subtract(sep['velocity'],r[mode]['exit'][2:5]))))
                assert delta<1.e-7
                return dict(error=delta,award=e,separation=sep,commands=step+1)
        assert not end,(r['launch'],mode,r['role'],a.events[-1])
    raise AssertionError('No legal first return')


def path(i):
    return ROOT/f'proof-{i}.json.gz'


def run(slot):
    slot = int(slot)
    optics = T.H.U.D.Z.E.bank()[2]
    with R.setup(slot,'common134') as (env,_),R.C.S.C.NEAR.local.partner.enabled([]):
        a = env[0]
        hardware = R.hardware(a)
        for i in range(slot,8,3):
            d = _read(T.path(i))
            assert d['plan']==_hash(T.PLAN)
            runs = []
            for r in d['rows']:
                g = _read(T.source(i,r['role']))
                p = g['points'][0]
                assert hardware==g['hardware']
                for mode in METHODS:
                    u = restore(r,p,np.array(env[-1]),optics,mode)
                    if r[mode]['paid']:
                        runs.append(dict(role=r['role'],mode=mode,**native(a,p,r,mode,u)))
            _write(path(i),dict(source=_hash(T.path(i)),runs=runs))
            print(i,len(runs),flush=True)


def report():
    paths = [Path(__file__),T.PLAN,T.Y.SUMMARY]
    assert all(_hash(Path(f))==h for f,h in _read(T.PLAN)['pins'].items())
    optics = T.H.U.D.Z.E.bank()[2]
    outcomes,verified,errors = [],[],[]
    for i in range(8):
        limits = np.array(_read(T.source(i,'retained'))['limits'])
        p = _read(path(i))
        pair = _read(T.path(i))
        assert pair['plan']==_hash(T.PLAN) and p['source']==_hash(T.path(i))
        paths.extend([path(i),T.path(i)])
        proofs = {(r['role'],r['mode']):r for r in p['runs']}
        assert len(proofs)==len(p['runs'])
        for r,role in zip(pair['rows'],T.ROLES,strict=True):
            assert r['role']==role and r['index']==i
            pt = _read(T.source(i,role))['points'][0]
            entry = {k:r[k] for k in ('role','launch','index','onset','paid')}
            assert r['paid']==(T.first_reply(pt['events']) is not None)
            for mode in METHODS:
                restore(r,pt,limits,optics,mode)
                row = r[mode]
                won = row['paid']
                entry[mode] = dict(paid=won,robust=won and all(row['shifts']),
                    first=next((j+1 for j,(w,c) in enumerate(r['curves'][mode]) if w),None))
                if won:
                    proof = proofs.pop((role,mode))
                    assert proof['award']['kind']=='legal_return' and proof['award']['side']==1
                    assert proof['commands']==proof['award']['step'] and proof['error']<1.e-7
                    errors.append(proof['error'])
                    verified.append(proof['commands'])
            outcomes.append(entry)
        assert not proofs
    common = {}
    for mode in METHODS:
        common[mode] = {}
        for role in T.ROLES:
            rows = [r for r in outcomes if r['index'] in T.COMMON and r['role']==role]
            assert len(rows)==3 and not any(r['paid'] for r in rows)
            common[mode][role] = {k:sum(r[mode][k] for r in rows) for k in ('paid','robust')}
    return dict(pins=T.S.W.T.G.B.A.pins(paths),results=outcomes,common=common,
        verified=len(verified),commands=sum(verified),max_error=max(errors,default=None),
        passed={k:all(r['paid']>=2 for r in v.values()) for k,v in common.items()})


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['common'],s['verified'],s['passed'])
    else:
        run(sys.argv[1])
