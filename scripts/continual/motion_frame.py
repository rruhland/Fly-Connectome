"""CL666. Transfer observation curvature independently of horizontal direction."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import numpy as np
from . import optical_errors as prior
from .optical_errors import job,worker,digest,model,visible_returns

ROOT = Path('artifacts/cl666_motion_frame')
GRID = np.arange(0,12.01,.25)


@lru_cache(None)
def basis(n):
    t = (np.arange(n)-.5*(n-1))/30
    square = .5*t*t
    unit = square-square.mean()
    return t[-1],square.mean(),t/(t@t),unit/(unit@unit)


def moments(x):
    _,_,s,a = basis(x.shape[-2])
    return s@x,a@x


def parameters(v,a,symmetric):
    design = np.empty((len(v),3,2 if symmetric else 4))
    design[:,:,0] = v
    design[:,:,1:] = np.eye(3)[:,2:] if symmetric else np.eye(3)
    z = design.transpose(0,2,1)
    gram,rhs = z@design,(z@a[...,None])[...,0]
    speed = np.linalg.norm(v,axis=1)
    table = []
    for k in GRID:
        cost = (speed-k)**2
        w = np.exp(-.5*(cost-cost.min())/max(.7**2,np.partition(cost,95)[95]))
        p = w
        for _ in range(5):
            p = p/p.sum()
            b = np.linalg.solve(np.einsum('i,ijk->jk',p,gram)+1.e-6*np.eye(design.shape[2]),p@rhs)
            error = np.linalg.norm(design@b-a,axis=1)
            p = w/(1.+(error/2.)**2)
        table.append([b[0],0.,0.,b[1]] if symmetric else b)
    return np.array(table)


@lru_cache(1)
def fit():
    x = model.windows(model.raw.positions(model.raw.SOURCE),3,2)
    x = x[(np.linalg.norm(np.diff(x,n=2,axis=1),axis=2)<.05).all(axis=1)]
    v,a = moments(x)
    return len(x),parameters(v,a,True),parameters(v,a,False)


def read(weights,v):
    k = min(np.linalg.norm(v)*4,len(weights)-1.)
    i = min(int(k),len(weights)-2)
    row = weights[i]+(k-i)*(weights[i+1]-weights[i])
    return row[0]*v+row[1:]


def project(x,a):
    t,mean,s,_ = basis(len(x))
    v = s@x
    return x.mean(axis=0)+t*v+(.5*t*t-mean)*a,v+t*a


def crossing(p,v,a,plane):
    gap = p[2]-plane
    g = a[2]
    disc = v[2]**2-2*g*gap
    if disc<=0:
        return None
    end = np.sqrt(disc)
    if v[2]<0:
        dt = 2.*gap/(end-v[2])
    elif g<0:
        dt = (-end-v[2])/g
    else:
        return None
    if dt<=0 or dt>model.H/30:
        return None
    return dt,(p+dt*(v+.5*dt*a))[:2],v+dt*a


class Frame:
    def __init__(self,weights):
        self.weights = weights
        self.recent = []

    def curve(self,x):
        return read(self.weights,basis(len(x))[2]@x)

    def update(self,tick,x,plane):
        if x is None:
            return None
        if self.recent:
            last,y = self.recent[-1]
            if tick-last!=2 or x[5]-y[5]>.65:
                self.recent.clear()
        self.recent = self.recent[-5:]+[(tick,np.array(x))]
        if len(self.recent)<3:
            return None
        points = np.stack([y[:3] for _,y in self.recent])
        a = self.curve(points)
        value = crossing(*project(points,a),a,plane)
        if value is None:
            return None
        dt,xy,v = value
        return tick+60*dt,xy,v


def held(weights):
    out = []
    for n in range(3,7):
        data = model.windows(model.raw.positions(model.raw.HELD),n,2)
        errors = []
        for sample in data:
            x = sample[:n]
            a = read(weights,basis(n)[2]@x)
            p,v = project(x,a)
            dt = 2/30
            pred = [p+dt*(v+.5*dt*a),x[-1]+2*model.secant(x)]
            errors.append(np.linalg.norm(np.array(pred)-sample[-1],axis=1))
        out.append((1000*np.median(errors,axis=0)).tolist())
    return out


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),job.ROOT/'errors.json',job.DATA,
             model.raw.SOURCE,model.raw.HELD,Path(model.raw.__file__),Path(model.__file__),
             Path(job.__file__),Path(prior.__file__),prior.body.MODEL,Path(prior.body.__file__),
             Path(visible_returns.__file__),Path(model.bus.pulses.sensor.__file__)}
    n,sym,free = fit()
    checks = held(sym)
    rows = []
    for mode in ('normal','missing'):
        for i in range(4):
            for actor in ('learned','ballistic'):
                src = job.ROOT/mode/f'{actor}-{i}.json.gz'
                files.add(src)
                d = worker._read(src)
                assert all(digest(k)==v for k,v in d['pins'].items())
                r = d['record']
                methods = (Frame(sym),Frame(free),job.Incoming(job.weights()),visible_returns.Flight())
                preds = [prior.forecast(r,m) for m in methods]
                keys = set.intersection(*(set(z) for z in preds))
                prev = 0
                for e in r['tape']['events']:
                    if e['kind']!='contact':
                        continue
                    t = e['time']
                    j = max((k for k in keys if prev<=(k-4)/60 and k/60<=t-.05),default=None)
                    errors = [] if j is None else [
                        [1000*(p[j][0]/60-t),*(p[j][2]-e['incoming'])] for p in preds]
                    rows.append(dict(mode=mode,i=i,actor=actor,first=not prev,contact=t,write=j,errors=errors))
                    prev = t
    summary = []
    for first in (True,False):
        cases = [r for r in rows if r['first']==first]
        a = np.array([r['errors'] for r in cases if r['errors']])
        summary.append(dict(n=len(cases),matched=len(a),mae=np.mean(abs(a),axis=0).tolist(),
                            bias=np.mean(a,axis=0).tolist()))
    y,_,old,_ = summary[1]['mae']
    passed = (summary[1]['matched']>=80 and y[0]<10 and y[2]<=.5*old[2] and y[3]<=.75*old[3]
              and all(a<b for a,b in checks))
    print(n,checks,summary,passed)
    worker._write(ROOT/'results.json',dict(summary=summary,rows=rows,n=n,symmetric=sym.tolist(),
        free=free.tolist(),held=checks,passed=passed,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
