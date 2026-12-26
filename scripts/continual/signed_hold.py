"""Forecast signed movement from a saved Desk 65 joint log. No device interface."""
import argparse
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import csv
import subprocess

import numpy as np
from . import hold_forecast as data

H = 3
ROOT = Path('artifacts/cl1174_signed_hold')


def features(q,u,i):
    """Read i precedes write i. Missing earlier increments are zero."""
    if not 0<i<len(q) or i>len(u):
        raise ValueError('Expected a current reading and previous target')
    dq = [q[i-j]-q[max(0,i-j-1)] for j in range(min(2,i))]
    du = [u[i-j-1]-u[i-j-2] for j in range(min(5,i-1))]
    return np.column_stack([u[i-1]-q[i],*dq,*([np.zeros(3)]*(2-len(dq))),
                            *du,*([np.zeros(3)]*(5-len(du)))])


class Memory:
    """Independent horizons. Shared coefficients plus regularized per-axis differences."""
    def __init__(self,shared=False,commands=False):
        self.shared = shared
        self.commands = commands
        size = (8+H)*(1 if shared else 4)
        self.p = np.repeat((4*np.eye(size))[None],H,axis=0)
        self.w = np.zeros((H,size))
        self.n = [0]*H

    def design(self,x,du):
        x = x.copy()
        if self.commands:
            x[:,:3] = 0.
        a = np.column_stack([x,du])
        if self.shared:
            return a
        return np.column_stack([a,(np.eye(3)[:,:,None]*a[:,None,:]).reshape(3,-1)])

    def learn(self,x,du,y):
        h = len(du)-1
        offsets = np.zeros((3,H))
        offsets[:,:h+1] = np.asarray(du).T
        a = self.design(x,offsets)
        p,w = self.p[h],self.w[h]
        gain = np.linalg.solve(np.eye(3)+a@p@a.T,a@p).T
        w += gain@(y-a@w)
        p -= gain@(a@p)
        self.n[h] += 1

    def predict(self,x):
        return self.w@self.design(x,np.zeros((3,H))).T


def stream(tape,models,frozen=()):
    """Yield one prospective forecast per read, including interrupted windows."""
    q,u,history = [],[],[]
    for i,(stamp,target,reading) in enumerate(tape):
        q.append(np.asarray(reading))
        if i:
            for h in range(1,min(i-1,H)+1):
                j = i-h
                du = np.diff(u[j-1:i],axis=0)
                for k,m in models.items():
                    if k not in frozen:
                        m.learn(history[j],du,q[i]-q[j])
            x = features(q,u,i)
            predictions = {k:m.predict(x) for k,m in models.items()}
            yield i,stamp,predictions
        else:
            x = None
        history.append(x)
        u.append(np.asarray(target))


def replay(trials,warm):
    if not 0<=warm<len(trials):
        raise ValueError('History must leave at least one test activation')
    models = dict(online=Memory(),shared=Memory(shared=True),commands=Memory(commands=True))
    rows,coverage = [],[]
    for index,(uid,tape) in enumerate(trials):
        if index==warm:
            models.update(frozen=deepcopy(models['online']),cold=Memory())
        count = 0
        for i,stamp,forecasts in stream(tape,models,('frozen',)):
            if index<warm or i+H>=len(tape) or len({t[1] for t in tape[i-1:i+H]})!=1:
                continue
            observed = np.array([t[2] for t in tape[i+1:i+H+1]])-tape[i][2]
            forecasts['still'] = np.zeros_like(observed)
            rows.append(dict(id=uid,at=stamp,end=tape[i+H][0],observed=observed.tolist(),
                             predictions={k:v.tolist() for k,v in forecasts.items()}))
            count += 1
        coverage.append(dict(id=uid,training=index<warm,held=count,eligible=max(0,len(tape)-1-H)))
    return dict(coverage=coverage,rows=rows)


def summary(rows):
    if not rows:
        return dict(n=0,scores={})
    y = np.array([r['observed'] for r in rows])
    peak = abs(y).max(axis=(1,2))
    warn = peak>=data.THRESHOLD
    scores = {}
    for k in rows[0]['predictions']:
        pred = np.array([r['predictions'][k] for r in rows])
        d = pred-y
        predicted = abs(pred).max(axis=(1,2))
        high = predicted>=data.THRESHOLD
        scores[k] = dict(signed=float(abs(d).mean()),peak=float(abs(predicted-peak).mean()),
                         endpoint=abs(d[:,-1]).mean(axis=0).tolist(),bias=d[:,-1].mean(axis=0).tolist(),
                         missed=int((warn&~high).sum()),false=int((~warn&high).sum()))
    return dict(n=len(rows),large=int(warn.sum()),scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,nargs='?')
    parser.add_argument('--history',type=int)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        raw = args.csv.read_text(encoding='utf-8-sig') if args.csv else data.recorded()
        warm = (0 if args.csv else 10) if args.history is None else args.history
        report = replay(list(data.read(StringIO(raw))),warm)
    except (ValueError,KeyError,csv.Error,OSError,subprocess.CalledProcessError) as e:
        parser.error(str(e))
    report.update(summary=summary(report['rows']),notice=data.NOTICE,axes=data.AXES)
    if args.json:
        print(json.dumps(report,allow_nan=False))
        return
    print(data.NOTICE)
    print('Predicted / observed three-read displacement in degrees, shoulder, elbow, wrist')
    for block in report['coverage']:
        if block['training']:
            continue
        uid = block['id']
        print(f"Activation {uid}, {block['held']}/{block['eligible']} unchanged windows")
        rows = [r for r in report['rows'] if r['id']==uid]
        if rows:
            r = max(rows,key=lambda r:np.abs(r['observed']).max())
            print(f"  Largest excursion window {r['at']:.1f}–{r['end']:.1f} ms",
                  np.round(r['predictions']['online'][-1],3),'/',np.round(r['observed'][-1],3))
    for k,v in report['summary']['scores'].items():
        print(f"{k:9} mean absolute error {v['signed']:.3f}°, peak error {v['peak']:.3f}°, "
              f"missed {v['missed']}, false warnings {v['false']}")


if __name__=='__main__':
    main()
