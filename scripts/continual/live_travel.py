"""Forecast the next three reads from the current command on saved Desk 65 logs."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

import numpy as np

from .opening_replay import LEVER, NOTICE, arm
from .turn_travel import windows

ROOT = Path(__file__).resolve().parents[2]/'artifacts/cl1263_live_travel'
N = 8+3+2


class Fit:
    def __init__(self,prior=None):
        self.xx = np.tile(4*np.eye(N),(3,1,1))
        self.xy = np.zeros((3,N)) if prior is None else 4*np.array(prior,dtype=float)
        self.n = 0

    def weights(self):
        return np.linalg.solve(self.xx,self.xy[...,None])[...,0]

    def learn(self,x,y):
        self.xx += x[:,:,None]*x[:,None,:]
        self.xy += x*y[:,None]
        self.n += 1


def travel(k,taps):
    w = k.reshape(3,8)
    return sum((w[:,j:]*taps[:,:8-j]).sum(axis=1) for j in range(3))


class Stream:
    def __init__(self,prior):
        self.base = arm.Profile().model.w
        self.impulse = arm.Profile().model
        self.prior = np.asarray(prior)
        self.online,self.cold = Fit(prior),Fit()

    def start(self):
        self.queue = deque()
        self.taps = np.zeros((3,8))
        self.changes = np.zeros((3,3))
        self.last = self.old = np.zeros(3)
        self.reset = Fit(self.prior)
        self.index = 0

    def step(self,stamp,command,encoder):
        u,q = np.asarray(command),np.asarray(encoder)
        dq = q-self.last
        self.impulse.update(self.taps,dq)
        done = None
        if len(self.queue)==3:
            past,x,row = self.queue.popleft()
            actual = q-past
            for fit in (self.online,self.cold,self.reset):
                fit.learn(x,actual-row['pred']['table'])
            done = dict(row,actual=actual,horizon=stamp-row['stamp'])
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = u-self.old
        self.changes[:,1:] = self.changes[:,:-1].copy()
        self.changes[:,0] = dq
        table = travel(self.base,self.taps)
        x = np.column_stack((self.taps,self.changes,u-q,table))
        pred = dict(still=np.zeros(3),table=table,impulse=travel(self.impulse.w,self.taps))
        pred['frozen'] = table+(x*self.prior).sum(axis=1)
        for k in ('online','cold','reset'):
            pred[k] = table+(x*getattr(self,k).weights()).sum(axis=1)
        row = dict(i=self.index,stamp=stamp,pred=pred,seen=self.online.n)
        self.queue.append((q.copy(),x,row))
        self.last,self.old = q.copy(),u.copy()
        self.index += 1
        return row,done

    def follow(self,key,tape):
        if not tape or tape[0][0]!=0 or any(tape[0][2]):
            raise ValueError('Expected relative time and initial encoder origin zero')
        self.start()
        rows = []
        for reading in tape:
            _,done = self.step(*reading)
            if done is not None:
                rows.append(dict(done,id=key,kind='other'))
        # Future commands may classify holds only after forecasting is finished.
        for i,kind,direction in windows(np.asarray([u for _,u,_ in tape])):
            if i<len(rows):
                rows[i].update(kind=kind,direction=direction)
        return rows


def grade(rows):
    if not rows:
        return dict(n=0)
    y = np.array([r['actual'] for r in rows])
    scores = {}
    for k in rows[0]['pred']:
        diff = np.array([r['pred'][k] for r in rows])-y
        scores[k] = dict(lift=float(abs(diff@LEVER).mean()),pitch=float(abs(diff.sum(axis=1)).mean()),
                         bias=float((diff@LEVER).mean()))
    return dict(n=len(rows),ms=np.percentile([r['horizon'] for r in rows],[0,50,100]).tolist(),
                continued=sum(int((r['actual']@LEVER)*r.get('direction',0)<-.5) for r in rows),
                mae=scores)


def summary(rows):
    return dict(all=grade(rows),turn=grade([r for r in rows if r['kind']=='turn']),
                hold=grade([r for r in rows if r['kind']=='hold']))


def review(trials,prior):
    model = Stream(prior)
    rows,entries = [],[]
    seen = set()
    for key,tape in trials:
        token = arm.fingerprint(tape)
        if token in seen:
            raise ValueError('Repeated activation in this replay')
        seen.add(token)
        part = model.follow(key,tape)
        entries.append(dict(id=key,incomplete=len(model.queue),**summary(part)))
        rows.extend(part)
    return dict(activations=entries,overall=summary(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('readings',type=Path)
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        prior = json.loads((ROOT/'fit.json').read_text())['weights']
        with args.readings.open(encoding='utf-8-sig',newline='') as f:
            out = review(arm.logs.read(f),prior)
    except (ValueError,KeyError,TypeError,csv.Error,OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(out,notice=NOTICE),allow_nan=False))
        return
    print(NOTICE)
    print('Three-read lift MAE (mm)       n    still  table impulse frozen online  reset   cold')
    for item in [*out['activations'],dict(id='total',**out['overall'])]:
        for name in ('turn','hold','all'):
            d = item[name]
            if d['n']:
                keys = 'still table impulse frozen online reset cold'.split()
                print(f"{item['id']:>16} {name:>8} {d['n']:5}",' '.join(f"{d['mae'][k]['lift']:6.2f}" for k in keys))
    if not out['overall']['all']['n']:
        print('No complete forecasts. Each activation needs at least four readings.')


if __name__=='__main__':
    main()
