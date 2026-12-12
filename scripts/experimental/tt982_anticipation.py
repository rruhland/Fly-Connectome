"""Predict the future public projection during recovery, learning after each approach."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt981_fast_teacher as H
from .tt4_transfer_trial import _read,_write,_hash

F = H.F
U = H.U
ROOT = Path('artifacts/tt982_anticipation')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.PLAN)
    files = [Path(__file__),H.PLAN,H.ROOT/'summary.json',U.PLAN]
    p['pins'].update(_read(U.PLAN)['pins'])
    cases = _read(U.PLAN)['experience']
    assert len(cases)==96
    for i,h in enumerate(_read(U.B.ROOT/'prior.json')['files']):
        f = U.B.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        cases.append(str(f))
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],cases=cases,
        method='At the first stored incoming packet with 0.25 < y <= .55 '
        'and vy < -2 estimate the projection that the camera will give '
        'at y=.1, while still recovering. Learn a local linear map of '
        'short history to residuals in projected width and travel time '
        'with both positive and negative outcomes. Targets are camera '
        'measurements, never true contact. Run chronologically from '
        'TT905 through TT919/934/957/969, predict before updating after '
        'each attempt. Contrast empty memory at TT919, frozen TT905, '
        'and constant velocity. All TT981 outcomes inspected. '
        'Historical observation test only. No new motor or score.',
        decision='Measure how early the TT979 fast right cue can be recognized. '
        'Report width and time errors on all valid later observations, '
        'precision and recall including missed early views. For early '
        'specialization require >=70% precision, >=60% recall and at '
        'least three of the TT981 five misses in the flagged cases. '
        'Report TT905 interference. No threshold sweep.'))


def projection(x):
    x,y,_,vx,vy,_ = x
    t = (-1.5-y)/vy
    return np.array([x+vx*t,t*60])


def example(w):
    for i,row in enumerate(w['pre']):
        x = row['x']
        if x is not None and .25<x[1]<=.55 and x[4]<-2:
            prior = w['pre'][i-1]['x'] if i else None
            if prior is None or prior[4]>=-.85:
                prior = x
            b = np.array(x)
            h = (b-[0.,.45,1.1,0.,-4.6,-.5])/[.25,.1,.18,1.,1.,1.4]
            # .05 m is the nominal location of a sampled .10 m crossing.
            initial = np.array([projection(b)[0],-93/b[4]])
            dx = (b-prior)/[.05,.05,.05,.35,.6,.6]
            v = np.r_[h,dx,initial[0]/.22,(initial[1]-20)/5]
            return i,initial,np.clip(v,-4,4)


def target(w):
    for j,(a,b) in enumerate(zip(w['pre'],w['pre'][1:])):
        x = b['x']
        if a['x'] is not None and x is not None and x[4]<-.85 and x[1]<=.10<a['x'][1]:
            return j+1,projection(x)


def fast(z):
    return bool(z is not None and z[0]>.30 and 0<z[1]<=17)


class Forecast:
    def __init__(self):
        self.keys = []
        self.offset = []

    def predict(self,x,base):
        if len(self.keys)<8:
            return base
        d = np.array(self.keys)-x
        dist = np.sum(d**2,1)
        k = np.argsort(dist)[:64]
        design = np.c_[np.ones(len(k)),d[k]]
        weight = np.exp(-.5*dist[k]/4)
        lhs = design.T*weight
        normal = lhs@design+.5*np.eye(design.shape[1])
        return base+np.linalg.solve(normal,lhs@np.array(self.offset)[k])[0]

    def add(self,x,base,y):
        self.keys.append(x)
        self.offset.append(y-base)


def stats(rows,policy):
    tp = fp = missed = 0
    err,leads,found = [],[],[]
    for r in rows:
        a,y = r[policy],r['actual']
        if fast(a):
            if fast(y):
                tp += 1
                leads.append(r['lead'])
                if not r['paid']:
                    found.append(r['id'])
            else:
                fp += 1
        elif fast(y):
            missed += 1
        if y and a:
            err.append(abs(np.subtract(y,a)))
    return dict(tp=tp,fp=fp,missed=missed,faults=len(found),n=len(err),
                mae=np.mean(err,axis=0).tolist() if err else None,lead=leads,ids=found)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    memory = dict(carry=Forecast(),frozen=Forecast(),empty=Forecast())
    data = []
    for i,f in enumerate(p['cases']):
        for pt in _read(Path(f))['points']:
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                start,end = example(w),target(w)
                y = end[1] if end else None
                predictions = {name:None for name in ('raw',*memory)}
                lead = None
                if start:
                    j,base,x = start
                    predictions['raw'] = base.tolist()
                    for name,m in memory.items():
                        predictions[name] = m.predict(x,base).tolist()
                    if end:
                        lead = end[0]-j
                        assert lead>0
                        for name,m in memory.items():
                            if name=='empty' and i<48 or name=='frozen' and i>=48:
                                continue
                            m.add(x,base,y)
                data.append(dict(i=i,id=[pt['card']['id'],k],paid=c['legal'],lead=lead,
                       actual=None if y is None else y.tolist(),**predictions))
    _write(ROOT/'readings.json.gz',data)
    z = {}
    for tag,lo,hi in [('earlier',0,48),('mixed',48,120),('last',96,120)]:
        rows = [r for r in data if lo<=r['i']<hi]
        z[tag] = {name:stats(rows,name) for name in ('raw',*memory)}
        print(tag,len(rows),z[tag],flush=True)
    failures = [[H.A.episode(b['job'])['card']['id'],b['c']['k']] for b in _read(H.PLAN)['jobs'] if not b['c']['paid']]
    captured = sum(i in z['mixed']['carry']['ids'] for i in failures)
    print('TT981',captured)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),readings=_hash(ROOT/'readings.json.gz'),
        groups=z,captured=captured,cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
