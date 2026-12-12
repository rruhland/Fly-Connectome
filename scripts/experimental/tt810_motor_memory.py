"""Carry the actuator response learned from every attempted movement across games."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.linalg import solve
from . import tt802_encoder_credit as T
from .tt4_transfer_trial import _read,_write,_hash

M,E,H,C = T.M,T.E,T.H,T.C
S,B = H.C.S,H.C.S.H
ROOT = Path('artifacts/tt810_motor_memory')
PLAN = ROOT/'protocol.json'
ROLES = ('fixed','reset','paid','fault','locked','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (M,E,T,H,H.C,S,B,B.B,S.T)]
    files += [Path(__file__),E.PLAN,S.PLAN,S.MODEL,T.PLAN,T.ROOT/'rows.json.gz',B.B.INDEX]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT691 identified a nonlinear response on earlier interventions. Recover '
        'its training normal equations. Add the encoder transitions up to +20 in '
        'every ordinary movement after the public award. At +10, before learning, '
        'forecast the realized TT788 closed-loop action with each motor model. '
        'One-step fits roll for ten steps without re-observing. Compare measured '
        'paddle position, orientation and tangential offset under a fixed incoming '
        'sight at predicted impact tick for all roles, actual radius where available. '
        'Each transition used once. All roles see the same commands and measurements. '
        'No replay of unchosen actions, labels or native state in forecasts.',
        gate='On later panels seek 20% lower mean center error than fixed, 10% '
        'lower than reset, lower on first five vs reset and lower fault error '
        'than either label alone. Require improved normal and offset vs fixed and '
        'better diagnostic actual radius error before action transfer. Inspect '
        'against locking after first 24 games. No native game claim.'))


def block(states,a,b):
    x = np.c_[states[:-1],B.reference(states)]
    return B.encode(x,a,b),states[1:,5:10]


def prior():
    train,_ = B.traces(dict(use=S.T.check()['use'],held=[]))
    a,b = B.layers('motor')
    h,y = [np.vstack(u) for u in zip(*(block(s,a,b) for s in train))]
    gram = h.T@h+1.e-5*len(y)*np.eye(h.shape[1])
    cross = h.T@y
    with np.load(S.MODEL) as z:
        np.testing.assert_allclose(a,z['a'])
        np.testing.assert_allclose(b,z['b'])
        np.testing.assert_allclose(np.linalg.solve(gram,cross),z['readout'],atol=1.e-9)
        return a,b,gram,cross,z['readout']


class Response:
    def __init__(self,seed):
        a,b,g,c,w = seed
        self.gram,self.cross = g.copy(),c.copy()
        self.w = w
        self.n = 0

    def update(self,h,y):
        self.gram += h.T@h
        self.cross += h.T@y
        self.w = solve(self.gram,self.cross,assume_a='pos',check_finite=False)
        self.n += len(y)


def path(m,state,d,a,b,models):
    stride,lo,hi = (u[:5] for u in m.limits)
    weights = np.stack([v.w for v in models.values()])
    s = np.tile(state,(len(weights),1))
    poses = [s[:,:5]]
    for drive in d:
        act = np.clip(drive-s@m.actor.gain.T,-.8,.8)
        ref = s[:,:5]+s[:,10:]
        du = np.clip(ref+stride*act,lo,hi)-ref
        dy = np.einsum('ij,ijk->ik',B.encode(np.c_[s,du],a,b),weights)
        s = np.c_[s[:,:5]+dy,dy,s[:,10:]+du-dy]
        poses.append(s[:,:5])
    return np.stack(poses,axis=1)


def collect(seed):
    m = M.Motor()
    a,b = seed[:2]
    models = {k:Response(seed) for k in ROLES}
    old = iter(_read(T.ROOT/'rows.json.gz'))
    for name in E.PANELS:
        for i in range(24):
            models['reset'] = Response(seed)
            _,g = E.game(name,i)
            for j,p in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if c['eligibility'].get('slow'):
                        continue
                    r = next(old)
                    assert (name,i,j,k)==tuple(r[l] for l in ('panel','i','j','k'))
                    ticks = w['ticks']
                    v = [w['pre'][-1]]+ticks[:21]
                    s = np.stack([B.B.body(t['q'],prev['q'],t['ref']) for prev,t in zip(v,v[1:])])
                    if len(s)==21:
                        t = ticks[10]
                        x = t['x']
                        d,e = m.readout(C.Memory('carry'),x,t['q'],ticks[9]['q'],t['ref'],m.policy.read(10,x)[0][10:])
                        q = path(m,s[10],d,a,b,models)
                        poses = m.mapper.predict(q.reshape(-1,5)).reshape(len(q),11,6)
                        measured = m.mapper.predict(s[10:,:5])
                        z = H.C.strike(np.tile(x,(len(q),1)),poses)
                        idx = int(np.clip(np.rint(z[0,0]*60),1,10))
                        diff = poses[:,idx]-measured[idx]
                        off = H.V.G.tangent(z)*1000
                        np.testing.assert_allclose(off[0],r['pred'][0],atol=1.e-6)
                        err = np.column_stack([np.linalg.norm(diff[:,:3],axis=1)*1000,
                            np.linalg.norm(diff[:,3:],axis=1)*1000,np.linalg.norm(off-r['target'],axis=1)])
                        yield dict(panel=name,i=i,j=j,k=k,first=p['opening_count']+k<5,paid=c['legal'],
                            shifts=err.tolist(),radii=np.linalg.norm(off,axis=1).tolist(),actual=r['radius'])
                    # Shared trajectory. Credit only after every prediction.
                    h,y = block(s,a,b)
                    for key,model in models.items():
                        if key=='fixed' or key=='locked' and name!=E.PANELS[0]:
                            continue
                        if key=='paid' and not c['legal'] or key=='fault' and c['legal']:
                            continue
                        model.update(h,y)
        print(name,models['carry'].n,flush=True)
    assert next(old,None) is None


def stats(rows):
    e = np.array([r['shifts'] for r in rows])
    f = np.array([r['first'] for r in rows])
    paid = np.array([r['paid'] for r in rows])
    native = np.array([r['actual'] for r in rows],float)
    diff = np.array([r['radii'] for r in rows])-native[:,None]
    return dict(n=len(e),faults=int(sum(~paid)),early=int(sum(f)),center=e[:,:,0].mean(0).tolist(),
                normal=e[:,:,1].mean(0).tolist(),offset=e[:,:,2].mean(0).tolist(),
                first=e[f,:,0].mean(0).tolist(),mistakes=e[~paid,:,0].mean(0).tolist(),
                radius=np.nanmean(abs(diff),axis=0).tolist())


def run():
    for f in (PLAN,E.PLAN,S.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    seed = prior()
    prep = process_time()-start
    rows = list(collect(seed))
    s = stats([r for r in rows if r['panel']!=E.PANELS[0]])
    panels = {k:stats([r for r in rows if r['panel']==k]) for k in E.PANELS}
    ok = (s['center'][-1]<=min(.8*s['center'][0],.9*s['center'][1]) and s['first'][-1]<s['first'][1]
          and s['mistakes'][-1]<min(s['mistakes'][2:4]) and
          all(s[k][-1]<s[k][0] for k in ('normal','offset','radius')))
    print(s,ok)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,panels=panels,held=s,
          rows=_hash(ROOT/'rows.json.gz'),advance=ok,prep=prep,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
