"""CL1821. Learn a signed early excursion before delayed tracking from public motion."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import response_shape as source
from .motion_reserve import HARDWARE, STEP

ROOT = Path('artifacts/cl1821_early_load')
FIT = ROOT/'results.json'
VARIANTS = ('shoulder','elbow','wrist','pulse')


@dataclass
class Scale:
    xx: float = 0.
    xy: float = 0.

    @property
    def estimate(self):
        return max(0.,self.xy/max(self.xx,1.e-12))

    def observe(self,x,y):
        # Information from one episode decays by half on each new movement.
        self.xx = .5*self.xx+float(x@x)
        self.xy = .5*self.xy+float(x@y)


def response(raw):
    return list(source.records(raw.decode()))


def details(r,clock,shape):
    i,u,q,t,a = r
    cell = (t,a) if clock=='dated' else ()
    x = source.basis(u,*cell)
    prior = source.predict(x,shape)[:,0]/STEP
    y = q[:,0]/STEP
    late = x[:,0,3:]@shape[0,3:]/STEP
    features = {k:-x[:,j,1:3].sum(1)/STEP for j,k in enumerate(VARIANTS[:3])}
    once = np.ones_like(u)
    features['pulse'] = source.basis(once,*cell)[:,0,1:3].sum(1)
    return dict(i=int(i),y=y,late=late,prior=prior,signals=features)


def score(q,y):
    a = abs(q-y)
    u = np.arange(3,5)
    offsets = np.arange(-.5,.51,.05)
    signs = (np.floor(q[u,None]+.5+offsets[None,:])>0)
    return dict(early=float(a[u].mean()),next=float(a[5:7].mean()),later=float(a[7:].mean()),
                read6=float(a[6]),positive=int((q[4]>=.5)),both=int(np.all(q[u]>=.5)),
                signs=signs.all(0).astype(int),prediction=q)


def run(trials,clock,shape):
    initial = [details(r,clock,shape) for r in trials]
    banks = {k:dict(frozen=Scale(),carry=Scale(),cold=Scale()) for k in VARIANTS}
    evaluated = []
    for row in initial:
        y,late = row['y'],row['late']
        test = row['i']>=51
        pred = dict(delay=late,prior=row['prior'],rest=np.zeros_like(y))
        coeff = {}
        for k,x in row['signals'].items():
            for role,s in banks[k].items():
                key = k+'_'+role
                pred[key] = late+x*s.estimate
                coeff[key] = s.estimate
                if (test and role!='frozen') or (not test and role!='cold'):
                    s.observe(x[3:5],(y-late)[3:5])
        if test:
            scores = {k:score(q,y) for k,q in pred.items()}
            evaluated.append(dict(id=row['i'],observed=y,coeff=coeff,scores=scores))
    out = {}
    for k in evaluated[0]['scores']:
        seq = [r['scores'][k] for r in evaluated]
        summary = {v:np.mean([t[v] for t in seq]) for v in ('early','next','later','read6')}
        summary.update({v:np.sum([t[v] for t in seq],axis=0) for v in ('positive','both','signs')})
        out[k] = summary
    for k in VARIANTS:
        for role in ('frozen','cold'):
            a,b = [np.array([r['scores'][k+'_'+m]['early'] for r in evaluated]) for m in ('carry',role)]
            idx = np.argmax(b-a)
            out[k+'_carry']['omit_vs_'+role] = float(1-np.delete(a,idx).sum()/np.delete(b,idx).sum())
    return dict(traces=evaluated,stats=out)


def calibration(trials,shape):
    # A single simulated response curve, weighted equally by step evidence.
    rows = [details(r,'nominal',shape) for r in trials]
    x = np.concatenate([r['signals']['shoulder'][3:5] for r in rows])
    y = np.concatenate([(r['y']-r['late'])[3:5] for r in rows])
    coef = max(0.,float(x@y/(x@x)))
    signed = shape.copy()
    signed[0,:3] = [0.,-coef,-coef]
    delayed = signed.copy()
    delayed[0,1:3] = 0.
    out = {}
    for k,w in [('signed',signed),('delay',delayed),('prior',shape)]:
        metrics = []
        for r in trials[10:]:
            a = source.predict(source.basis(r[1]),w)/STEP
            b = r[2]/STEP
            metrics.append(score(a[:,0],b[:,0]))
        out[k] = dict(gain=w,normalized=w/w[:,-1:],metrics=metrics)
    return out


def main():
    raw = subprocess.check_output(['git','show',HARDWARE])
    trials = response(raw)
    assert [int(r[0]) for r in trials]==list(range(41,59))
    shape = source.fit(trials[:10],np.array(json.loads(source.BASE.read_bytes())['gain']))['shape']
    files = [Path(__file__),Path(source.__file__),Path(__file__).with_name('motion_reserve.py'),
             source.BASE,ROOT/'PROTOCOL.md']
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    pins[HARDWARE] = sha256(raw).hexdigest()
    out = {k:run(trials,k,shape) for k in ('nominal','dated')}
    out.update(calibration=calibration(trials,shape),pins=pins,cpu=process_time())
    with FIT.open('x') as f:
        json.dump(out,f,allow_nan=False,default=lambda a:a.tolist())
        f.write('\n')


if __name__=='__main__':
    main()
