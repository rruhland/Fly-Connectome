"""CL1371. Causal first-rise forecasts for offline rehearsal from public records."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import arc_crossing as arc
from .opening_replay import LEVER

ROOT = Path('artifacts/cl1371_rise_forecast')
MODEL = ROOT/'fit.json'
CENTER = 45.


def observe(tape,samples):
    """Freeze at the first observed reversal, before that read's command."""
    marks = []
    for m,*_ in samples:
        if m.read<0 or m.gap is None or m.dx is None:
            continue
        if m.frame>m.read or (marks and (m.frame<=marks[-1].frame or m.read<marks[-1].read)):
            raise ValueError('Invalid observation clock')
        marks.append(m)
        if len(marks)<3:
            continue
        a,b,c = marks[-3:]
        left,right = b.frame-a.frame,c.frame-b.frame
        if b.gap>=min(3.8,a.gap,c.gap) or max(left,right)>85:
            continue
        prefix = [t for t in tape if t[0]<=m.read+1.e-5]
        if len(prefix)<3 or abs(prefix[-1][0]-m.read)>1.e-5:
            return None
        times,u,q = map(np.asarray,zip(*prefix,strict=True))
        if not np.isfinite(times).all() or np.any((np.diff(times)<20)|(np.diff(times)>50)):
            return None
        q = q-q[0]
        z = q@LEVER
        drive = u[-2]-q[-1]
        step = u[-2]-u[-3]
        x = np.array([1.,(marks[0].gap-9)/4,b.gap-2,(a.gap-b.gap)/left*20,
                      (c.gap-b.gap)/right*20,(b.frame+40)/100,(left-33)/33,
                      (right-33)/33,b.dx,(c.dx-b.dx)/right*20,
                      z[-1]/20,(z[-1]-z[-3])/12,drive@LEVER/15,step@LEVER/10,
                      *drive,*step])
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite features')
        return dict(at=m.read,x=x.tolist(),first=b.frame)
    return None


def record(tape,samples,delay=40):
    obs = observe(tape,samples)
    if obs is None:
        return None
    label = arc.observe([p for p,*_ in samples],[r[0] for r in tape],[r[2] for r in tape],delay)
    obs['label'] = None
    if label and obs['at']<label['low_ms']+label['offset_ms']-delay:
        obs.update(label=label['rise_mm'],apparent=label['low_ms']+label['offset_ms']-delay)
    return obs


class Memory:
    """Only update with previously completed flights from this installation."""
    def __init__(self,w):
        self.w = np.asarray(w,float)
        if self.w.shape!=(20,) or not np.isfinite(self.w).all():
            raise ValueError('Invalid transfer weights')
        self.gram = np.diag([1.,2.])
        self.error = np.zeros(2)
        self.cold = np.eye(len(w))*4
        self.target = np.zeros_like(self.w)
        self.n = 0
        self.total = 0.

    def features(self,x):
        delta = float(self.w@x)
        return np.array([1.,delta/25]),CENTER+delta

    def predict(self,x):
        a,base = self.features(x)
        return dict(frozen=base,offset=base+self.error[0]/(1+self.n),
                    affine=float(base+a@np.linalg.solve(self.gram,self.error)),
                    constant=CENTER,mean=self.total/self.n if self.n else CENTER,
                    cold=float(CENTER+np.asarray(x)@np.linalg.solve(self.cold,self.target)))

    def learn(self,x,y):
        if not np.isfinite(y) or not np.isfinite(x).all():
            raise ValueError('Invalid lesson')
        a,base = self.features(x)
        self.gram += np.outer(a,a)
        self.error += (y-base)*a
        self.cold += np.outer(x,x)
        self.target += (y-CENTER)*np.array(x)
        self.n += 1
        self.total += y


def review(stream,w):
    model = Memory(w)
    for r in stream:
        row = dict(n=model.n)
        if r:
            row.update(at=r['at'],forecast=model.predict(r['x']),observed=r['label'])
            if r['label'] is not None:
                model.learn(r['x'],r['label'])
        yield row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=arc.NOTICE)
    parser.add_argument('session',type=Path)
    records = arc.report.records(parser.parse_args().session)
    result = list(review((record(*r) for r in records),json.loads(MODEL.read_text())['w']))
    if not result:
        parser.error('No active records')
    print(json.dumps(dict(notice=arc.NOTICE,drops=result),allow_nan=False,indent=2))
