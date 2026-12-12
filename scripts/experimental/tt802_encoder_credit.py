"""Recalibrate one motor forecast with the later encoder path of the issued action."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt801_flight_classes as F
from .tt4_transfer_trial import _read,_write,_hash

E,M,C = F.E,F.M,F.C
H = E.H
ROOT = Path('artifacts/tt802_encoder_credit')
PLAN = ROOT/'protocol.json'
ROLES = ('raw','reset','paid','fault','locked','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (F,E,M,C,H,H.C,H.V.G)]
    files += [Path(__file__),E.PLAN,F.PLAN,F.ROOT/'summary.json',F.ROOT/'rows.json.gz']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT788 historical ordinary movement. At +10 predict vector error in the '
        'contact plane of this drive. Teach from later public encoders through +20 '
        'using the SAME incoming sight, no dependence on release visibility or contact '
        'label. Recursive ridge. Weight unsuccessful commands four. Include initial '
        'body, anticipation, movement, acceleration and joint slack. Compare risk of '
        'deflection (offline TT801 class 1) by magnitude at 70 mm. First panel informed '
        'threshold and later fault types known. Hold ball projection fixed to isolate '
        'motor error. Check native contact radius from diagnostic records separately.',
        gate='On later two panels seek >=15% lower mean Euclidean error vs raw and reset, '
        'also lower error on failed approaches than paid and fault alone. Require at '
        'least two more edge cases in top 2% than raw to change eligibility. For motor '
        'effect require lower native radius MAE. No grade or simulator data in training.'))


def read(m,x,q,prev,ref,d):
    _,t,path = m.predict(x,q,prev,ref,d)
    z = H.C.strike(np.asarray(x)[None],m.mapper.predict(path)[None])[0]
    i = int(np.clip(round(t),1,9))
    state = H.F.B.body(q,prev,ref)
    dq = np.diff(path,axis=0)
    p = np.r_[1.,(t-6.)/2.,z[1:4]/.05,z[5:8],state[:5],state[5:10]*30,state[10:]*5,
              path[i]-path[0],dq[i]*30,(dq[i]-dq[i-1])*120,d[:i].mean(0)]
    return H.V.G.tangent(z[None])[0]*1000,np.clip(p,-4.,4.)


def observed(m,x,ticks):
    if len(ticks)<21:
        return None
    path = np.array([r['q'][:5] for r in ticks[10:21]])
    z = H.C.strike(np.asarray(x)[None],m.mapper.predict(path)[None])
    return H.V.G.tangent(z)[0]*1000


class Credit:
    def __init__(self):
        self.a = self.b = None

    def predict(self,u):
        if self.a is None:
            return np.zeros(3)
        return u@np.linalg.solve(self.a,self.b)

    def update(self,u,err,paid):
        if self.a is None:
            self.a = 5.*np.eye(len(u))
            self.b = np.zeros((len(u),3))
        w = 1. if paid else 4.
        self.a += w*np.outer(u,u)
        self.b += w*np.outer(u,np.clip(err,-25.,25.))


def diagnostic(m,w,p):
    hit = next((e for e in p['events'] if e['kind']=='contact' and e['side']==1 and
                w['t']<=e['step']<=w['t']+23),None)
    if hit is None:
        return None
    a = np.array(hit['ball'])-hit['racket']
    i = min(hit['step']-w['t']-1,len(w['ticks'])-1)
    n = m.mapper.predict(np.array(w['ticks'][i]['q'][:5]))[0,3:]
    return float(1000*np.linalg.norm(a-n*(n@a)))


def cases():
    m = M.Motor()
    rows = iter(_read(F.ROOT/'rows.json.gz'))
    models = {k:Credit() for k in ROLES}
    for name in E.PANELS:
        for i in range(24):
            models['reset'] = Credit()
            z,g = E.game(name,i)
            for j,p in enumerate(g['points']):
                for k,(w,v) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if v['eligibility'].get('slow'):
                        continue
                    a,b = w['ticks'][9:11]
                    x,body = b['x'],(b['q'],a['q'],b['ref'])
                    d,e = m.readout(C.Memory('carry'),x,*body,m.policy.read(10,x)[0][10:])
                    off,u = read(m,x,*body,d)
                    pred = np.stack([off+s.predict(u) for s in models.values()])
                    target = observed(m,x,w['ticks'])
                    if target is not None:
                        for key,s in models.items():
                            if key=='raw' or key=='locked' and name!=E.PANELS[0]:
                                continue
                            if key=='paid' and not v['legal'] or key=='fault' and v['legal']:
                                continue
                            s.update(u,target-off,v['legal'])
                    prior = next(rows)
                    assert (name,i,j,k)==tuple(prior[c] for c in ('panel','i','j','k'))
                    assert abs(np.linalg.norm(off)-prior['x'][0])<1.e-8
                    yield dict(panel=name,i=i,j=j,k=k,label=prior['actual'],pred=pred.tolist(),
                        target=None if target is None else target.tolist(),radius=diagnostic(m,w,p))
        print(name,flush=True)
    assert next(rows,None) is None


def stats(rows):
    z = [r for r in rows if r['target'] is not None]
    err = np.linalg.norm(np.array([r['pred'] for r in z])-np.array([r['target'] for r in z])[:,None],axis=2)
    y = np.array([r['label'] for r in rows])
    native = np.array([r['radius'] if r['radius'] is not None else np.nan for r in rows])
    rad = np.linalg.norm(np.array([r['pred'] for r in rows]),axis=2)
    out = dict(n=len(rows),measured=len(z),edge=int(sum(y==1)),fault_targets=sum(r['label']!=0 for r in z))
    for j,key in enumerate(ROLES):
        top = np.argsort(-rad[:,j])[:round(.02*len(y))]
        active = rad[:,j]>=70.
        out[key] = dict(error=float(err[:,j].mean()),fault=float(err[[r['label']!=0 for r in z],j].mean()),
                        native=float(np.nanmean(abs(native-rad[:,j]))),top=int(sum(y[top]==1)),
                        flags=int(sum(active)),captured=int(sum(y[active]==1)),wins=int(sum(y[active]==0)))
    return out


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==h for k,h in _read(f)['pins'].items())
    start = process_time()
    rows = list(cases())
    s = stats([r for r in rows if r['panel']!=E.PANELS[0]])
    panels = {k:stats([r for r in rows if r['panel']==k]) for k in E.PANELS}
    v = s['carry']
    motor = (v['error']<=.85*min(s[k]['error'] for k in ('reset','raw')) and
             v['fault']<min(s[k]['fault'] for k in ('paid','fault')) and v['native']<s['raw']['native'])
    advance = motor and v['top']>=s['raw']['top']+2
    print(s,motor,advance)
    _write(ROOT/'rows.json.gz',rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),held=s,panels=panels,motor=motor,advance=advance,
        rows=_hash(ROOT/'rows.json.gz'),seconds=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
