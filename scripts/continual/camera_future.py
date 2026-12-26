"""Learn short camera forecasts from delayed side-view marks, without motors."""
import argparse
import csv
from collections import deque
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .return_track import read

WEIGHTS = Path(__file__).resolve().parents[2]/'artifacts/cl1255_camera_future/weights.json'
MODES = ('still','linear','cold','frozen','reset','online')
DIM = 11
NOTICE = ('Saved side-camera readings only. Both axes use held ball radii. '
          'Predictions concern the image 100 ms ahead by host stamp, without a physical contact estimate.')


class Fit:
    def __init__(self,prior=None):
        self.gram = np.eye(DIM)*8.
        self.target = np.zeros((DIM,2)) if prior is None else 8.*np.array(prior,dtype=float)
        if self.target.shape!=(DIM,2) or not np.isfinite(self.target).all():
            raise ValueError('Invalid visual prior')
        self.n = 0

    def weights(self):
        return np.linalg.solve(self.gram,self.target)

    def learn(self,x,y):
        self.gram += np.outer(x,x)
        self.target += np.outer(x,y)
        self.n += 1


def features(trio):
    a,b,c = trio
    left,right = b.frame-a.frame,c.frame-b.frame
    if min(left,right)<8 or max(left,right)>85 or not 0<=c.read-c.frame<=85:
        return None
    z = np.array([[p.dx,p.gap] for p in trio])
    u,v = 33.*np.diff(z,axis=0)/np.array([[left],[right]])
    lag = c.read-c.frame
    linear = z[-1]+(z[-1]-z[0])*((100.+lag)/(left+right))
    x = np.array([1.,c.dx/3,(c.gap-4.)/4,u[0],v[0],u[1]/2,v[1]/2,
                  abs(v[1])/2,max(0.,3.-c.gap),max(0.,-v[1]-c.gap/3),lag/30])
    return x,z[-1],linear


class Learner:
    def __init__(self,prior):
        self.prior = np.asarray(prior)
        self.online = Fit(prior)
        self.cold = Fit()
        self.start()

    def start(self):
        self.reset = Fit(self.prior)
        self.trio = deque(maxlen=3)
        self.pending = deque()
        self.frame = self.last = -np.inf

    def observe(self,m):
        if not np.isfinite([m.frame,m.read]).all() or m.frame>m.read or m.read<self.last or m.frame<=self.frame:
            raise ValueError('Expected ordered deliveries with strictly increasing frame times')
        self.last,self.frame = m.read,m.frame
        if m.read<0:
            return None,None
        while self.pending and self.pending[0][0]+20<m.frame:
            self.pending.popleft()
        if m.gap is None or m.dx is None:
            self.trio.clear()
            return None,None
        if not np.isfinite([m.gap,m.dx]).all():
            raise ValueError('Nonfinite optical measurement')
        learned = None
        if self.pending and self.pending[0][0]-20<=m.frame:
            due,x,entry = self.pending.popleft()
            y = np.array([m.dx,m.gap])
            for model in (self.cold,self.online,self.reset):
                model.learn(x,y-entry['pred']['linear'])
            learned = dict(entry,target=y.tolist(),frame=m.frame,received=m.read)
        if self.trio and m.frame-self.trio[-1].frame>85:
            self.trio.clear()
        self.trio.append(m)
        if len(self.trio)<3 or (v:=features(self.trio)) is None:
            return None,learned
        x,current,linear = v
        pred = dict(still=current.tolist(),linear=linear.tolist(),frozen=(linear+x@self.prior).tolist())
        for key in ('cold','online','reset'):
            pred[key] = (linear+x@getattr(self,key).weights()).tolist()
        entry = dict(at=m.read,n=self.online.n,pred=pred)
        self.pending.append((m.read+100.,x,entry))
        return entry,learned


def replay(history,learner):
    seen = set()
    for key,marks in history:
        if not key or key in seen:
            raise ValueError('Expected distinct contiguous activation IDs')
        seen.add(key)
        learner.start()
        n = learner.online.n
        offered,rows = 0,[]
        for mark in marks:
            pred,label = learner.observe(mark)
            offered += int(pred is not None)
            if label:
                rows.append(label)
        yield dict(id=key,prior=n,offered=offered,rows=rows)


def summary(rows):
    def error(k,j):
        return mean(abs(r['target'][j]-r['pred'][k][j]) for r in rows)
    return {k:[error(k,0),error(k,1)] for k in MODES} if rows else {}


def review(stream):
    return list(replay(read(stream),Learner(json.loads(WEIGHTS.read_text())['weights'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path,help='Desk 65 optical.csv')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        with args.csv.open(encoding='utf-8-sig') as stream:
            records = review(stream)
        if not records:
            raise ValueError('No optical readings')
    except (csv.Error,KeyError,TypeError,ValueError,OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,records=records),allow_nan=False))
        return
    print(NOTICE)
    print('Mean absolute error by activation. Each pair gives lateral / vertical gap.')
    print('ID      Prior   Scored/issued   Linear       Frozen       Online')
    for r in records:
        s = summary(r['rows'])
        print(f"{r['id']:8}{r['prior']:5}   {len(r['rows']):4}/{r['offered']:<6}",
              '  '.join('/'.join(f'{x:5.2f}' for x in s[k]) for k in ('linear','frozen','online')) if s else 'Unavailable')


if __name__=='__main__':
    main()
