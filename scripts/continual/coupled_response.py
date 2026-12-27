"""CL1690. Fit a coupled step response with a temporary off-axis displacement."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import response_shape as shape, peer_motion_score as events, hold_forecast as logs
from .response_shape import STEP, LEVER

ROOT = Path('artifacts/cl1690_coupled_response')
PRIOR = shape.ROOT/'results.json'
NAMES = ('elbow','independent','unconstrained','carry','frozen','cold','reverse','erase')


class Memory:
    """Add two losses per completed movement. Kernels map targets to positions."""

    def __init__(self,base):
        self.base = np.asarray(base,dtype=float)
        if self.base.shape!=(3,9) or not np.isfinite(self.base).all():
            raise ValueError('Need three finite response curves')
        self.xx = np.zeros((27,27))
        self.xy = np.zeros((27,3))
        self.n = 0

    def update(self,x,q):
        x,q = np.asarray(x,float),np.asarray(q,float)
        if (x.shape!=(len(q),3,9) or q.shape!=(len(q),3) or len(q)<2 or
                not np.isfinite(x).all() or not np.isfinite(q).all()):
            raise ValueError('Invalid response history')
        residual = q-shape.predict(x,self.base)
        # Joint displacement is in degrees. Give a step twice the weight
        # of a position in the stacked least squares problem.
        a = x.reshape(len(x),27)
        left = np.vstack([a,2*np.diff(a,axis=0)])
        right = np.vstack([residual,2*np.diff(residual,axis=0)])
        self.xx += left.T@left
        self.xy += left.T@right
        self.n += 1

    def fit(self,mode='carry'):
        if mode not in ('independent','unconstrained','carry'):
            raise ValueError('Unknown response family')
        w = np.zeros((3,3,9))
        for j in range(3):
            # Penalize variations in the correction over response age.
            # A shared long gain would add offsets when the body is still.
            own = (np.arange(27)//9)==j
            keep = own if mode=='independent' else np.ones(27,bool)
            if mode!='unconstrained':
                keep &= np.arange(27)%9!=8
            d = np.diff(np.eye(9),n=2,axis=0)
            reg = np.diag(np.where(own,1.,4.))+np.kron(np.eye(3),d.T@d)
            a = (self.xx+reg)[np.ix_(keep,keep)]
            w[j].reshape(-1)[keep] = np.linalg.solve(a,self.xy[keep,j])
            w[j,j] += self.base[j]
        return w


def readout(w,mode):
    result = w.copy()
    off = ~np.eye(3,dtype=bool)
    if mode=='erase':
        result[off] = 0.
    elif mode=='reverse':
        result[off] *= -1.
    else:
        raise ValueError('Choose erase or reverse')
    return result


def predict(x,w):
    return np.einsum('taj,baj->tb',x,w)


def histories(trials):
    base = np.array(json.loads(PRIOR.read_bytes())['fits']['elbow'])
    reference = Memory(base).fit()
    fit,cold = Memory(base),Memory(base)
    for key,u,q,read,ack in trials:
        x = shape.basis(u,read,ack)
        if int(key)>50:
            model = fit.fit()
            frozen = model.copy() if int(key)==51 else frozen
            weights = dict(elbow=reference,independent=fit.fit('independent'),
                unconstrained=fit.fit('unconstrained'),carry=model,frozen=frozen,cold=cold.fit(),
                reverse=readout(model,'reverse'),erase=readout(model,'erase'))
            yield key,u,q,weights,dict(recorded=x,nominal=shape.basis(u))
            cold.update(x,q)
        fit.update(x,q)


def assess(u,q,y):
    a,b = (np.rint(v/STEP).astype(int) for v in (q,y))
    truth = {k:f for k,f in events.approaches(a).items() if f['event']}
    guesses = {k:f for k,f in events.approaches(b).items() if f['event']}
    exact = {k for k in truth.keys()&guesses.keys() if truth[k]['step']*guesses[k]['step']>0}
    held = {k for k in truth if np.array_equal(u[k[0]],u[k[0]-1])}
    def pairs(d):
        return [[int(i),int(j)] for i,j in sorted(d)]
    error = y-q
    step = np.diff(error,axis=0)
    return dict(truth=pairs(truth),held=pairs(held),caught=pairs(exact),extra=pairs(set(guesses)-exact),
           held_caught=pairs(held&exact),q=np.round(y/STEP,4).tolist(),
           position=float(abs(error[1:]).mean()),step=float(abs(step).mean()),
           lift=float(abs(error[1:]@LEVER).mean()),lift_step=float(abs(step@LEVER).mean()),
           two=float(abs(error[2:]-error[:-2]).mean()),early=float(abs(step[:5]).mean()),
           axes=abs(error[1:]).mean(0).tolist())


def summarize(rows,clock):
    out = {}
    for mode in NAMES:
        views = [r[clock][mode] for r in rows]
        metrics = {k:float(np.mean([v[k] for v in views])) for k in
                   ('position','step','lift','lift_step','two','early')}
        for k in ('truth','held','caught','extra','held_caught'):
            metrics[k] = [[r['id'],*p] for r,v in zip(rows,views,strict=True) for p in v[k]]
        out[mode] = metrics
    return out


def main():
    start = process_time()
    raw = logs.recorded()
    rows = []
    for key,u,q,weights,designs in histories(shape.records(raw)):
        item = dict(id=int(key),kernels={k:v.tolist() for k,v in weights.items()})
        for clock,x in designs.items():
            item[clock] = {k:assess(u,q,predict(x,v)) for k,v in weights.items()}
        rows.append(item)
    assert [r['id'] for r in rows]==list(range(51,59))
    stats = {k:summarize(rows,k) for k in designs}
    sub = dict(first=summarize(rows[:1],'recorded'),later=summarize(rows[1:],'recorded'))
    omit = [summarize(rows[:i]+rows[i+1:],'recorded') for i in range(len(rows))]
    files = [ROOT/'PROTOCOL.md',PRIOR,Path(__file__),*(Path(m.__file__) for m in (shape,logs,events))]
    data = dict(rows=rows,stats=stats,omit=omit,**sub,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
                git={logs.SOURCE:sha256(raw.encode()).hexdigest()})
    with (ROOT/'results.json').open('x') as f:
        json.dump(data,f,allow_nan=False)
        f.write('\n')
    for k,v in stats['recorded'].items():
        print(k,*[round(v[t],4) for t in ('position','step','lift','early')],v['caught'],len(v['extra']))


if __name__=='__main__':
    main()
