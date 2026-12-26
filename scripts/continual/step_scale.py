"""CL1359. Predict the entire joint trajectory from previous requests only."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import response_shape as ref
from .response_shape import STEP,LEVER

ROOT = Path('artifacts/cl1359_step_scale')


def design(u):
    v = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    excess = v-np.clip(v,-8*STEP,8*STEP)
    return ref.basis(u),ref.basis(np.cumsum(excess,axis=0))[:,:,:8]


class Fit:
    def __init__(self,w,split):
        self.w = w.copy()
        self.n = 16 if split else 8
        self.A = np.repeat(np.eye(self.n)[None],3,axis=0)
        self.b = np.zeros((3,self.n))

    def predict(self,u):
        x,t = design(u)
        a = np.concatenate([x[:,:,:8],t],axis=2)[:,:,:self.n]
        return ref.predict(x,self.w)+ref.predict(a,self.coefficients())

    def coefficients(self):
        return np.stack([np.linalg.solve(a,b) for a,b in zip(self.A,self.b,strict=True)])

    def learn(self,u,q):
        x,t = design(u)
        residual = q-ref.predict(x,self.w)
        a = np.concatenate([x[:,:,:8],t],axis=2)[:,:,:self.n]
        # Fit positions and velocity increments together.
        a = np.concatenate([a,2*np.diff(a,axis=0)])
        residual = np.concatenate([residual,2*np.diff(residual,axis=0)])
        self.A += np.einsum('iaj,iak->ajk',a,a)
        self.b += np.einsum('iaj,ia->aj',a,residual)


def masks(u):
    inc = np.diff(u,axis=0,prepend=np.zeros((1,3)))[:-1]
    sign = np.zeros(3)
    reverse = []
    for x in inc:
        reverse.append(x*sign<0)
        sign = np.where(x==0,sign,np.sign(x))
    active = abs(inc)>0
    large = abs(inc)>8*STEP+.005
    return dict(held=~active,turn=np.array(reverse),small=active&~large,large=large,
                all=np.ones_like(active),early=np.broadcast_to(np.arange(len(inc))[:,None]<5,inc.shape))


def measure(y,q,sections):
    change = np.diff(y-q,axis=0)
    out = {}
    for key,mask in sections.items():
        valid = mask.any(axis=1)
        if valid.any():
            out[key] = dict(n=int(mask.sum()),delta=float(abs(change[mask]).mean()),
                            position=float(abs((y-q)[1:][mask]).mean()),
                            lift=float(abs((y-q)[1:][valid]@LEVER).mean()),
                            travel=float(abs(change[valid]@LEVER).mean()))
    return out


def summary(rows):
    out = {}
    for label in rows[0]['scores']:
        scores = [r['scores'][label] for r in rows]
        out[label] = {}
        for group in sorted(set().union(*scores)):
            data = [r[group] for r in scores if group in r]
            means = {k:float(np.mean([r[k] for r in data])) for k in ['delta','position','lift','travel']}
            out[label][group] = dict(means,n=sum(r['n'] for r in data),attempts=len(data))
    return out


def main():
    start = process_time()
    src = ref.ROOT/'results.json'
    base = json.loads(src.read_text())
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,base['pins'])}
    raw = ref.arm.logs.recorded()
    assert sha256(raw.encode()).hexdigest()==base['digest']
    trials = list(ref.records(raw))
    original,elbow = (np.array(base['fits'][k]) for k in ('original','elbow'))
    fits = {label:Fit(original,'split' in label) for label in ('linear','split','online_linear','online_split')}
    for _,u,q,*_ in trials[:10]:
        for f in fits.values():
            f.learn(u,q)
    rows = []
    for id_,u,q,*_ in trials[10:]:
        masks_ = masks(u)
        x = ref.basis(u)
        estimates = dict(original=ref.predict(x,original),elbow=ref.predict(x,elbow),
                         **{k:f.predict(u) for k,f in fits.items()})
        scores = {k:measure(y,q,masks_) for k,y in estimates.items()}
        rows.append(dict(id=id_,scores=scores))
        for k,f in fits.items():
            if k.startswith('online'):
                f.learn(u,q)
    stats = dict(all=summary(rows),omit=summary([r for r in rows if r['id']!='56']))
    for name,s in stats['all'].items():
        print(name,[round(s[g]['delta'],5) for g in ('all','held','turn','small','large','early')],
              round(s['all']['lift'],4),round(s['all']['travel'],4))
    d = dict(stats=stats,rows=rows,coefficients={k:f.coefficients().tolist() for k,f in fits.items()},
             cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                           for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
