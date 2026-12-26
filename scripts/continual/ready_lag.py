"""Observe camera lag from ordinary motion, offline with saved Ready v3 drops."""
import argparse
from bisect import bisect_right
import json
from math import sqrt
from pathlib import Path
from statistics import median
from . import ready_feedback as core


def measure(record,lever):
    if record.get('active') is None:
        return
    start = core.number(record['active'])
    ticks,z = [],[]
    for t in record['exchanges']:
        now = core.number(t['sampled'])-start
        if now<0 or now>1.:
            continue
        if ticks and not 0<now-ticks[-1]<=.085:
            break
        ticks.append(now)
        z.append(sum(a*b for a,b in zip(lever,core.pitch(t['q']),strict=True)))
    if len(z)<6 or max(z)-min(z)<5:
        return
    # Use the same frames at every delay, bracketing every interpolation.
    frames = []
    for s,m in zip(record['samples'],record['marks'],strict=True):
        stamp = core.number(s['stamp'])-start
        if stamp>=ticks[0]+.08 and core.number(s['sampled'])-start<=ticks[-1] and m[0]:
            frames.append((stamp,-core.number(m[0][1])))
    if len(frames)<6:
        return
    def center(values):
        mid = core.mean(values)
        return [x-mid for x in values]
    def interpolate(t):
        i = bisect_right(ticks,t)
        if i>=len(ticks):
            return z[-1]
        return z[i-1]+(z[i]-z[i-1])*(t-ticks[i-1])/(ticks[i]-ticks[i-1])
    y = center([v for t,v in frames])
    energy = sum(v*v for v in y)
    if energy<len(frames)*4:
        return
    def cost(lag):
        x = center([interpolate(t-lag*.001) for t,_ in frames])
        xx = sum(v*v for v in x)
        xy = sum(a*b for a,b in zip(x,y))
        # Only a positive scale is consistent with the downward image y-axis.
        return 1-max(xy,0)**2/(energy*max(xx,1.e-10))
    losses = [(cost(k),k) for k in range(20,81)]
    loss,ms = min(losses)
    return dict(ms=ms,n=len(y),correlation=sqrt(max(0,1-loss)),residual_px=sqrt(max(0,loss*energy/len(y))))


class History:
    def __init__(self,model=None):
        self.last = self.smooth = 40.
        self.learner = core.Replay(model)

    def observe(self,record):
        # A drop only informs later openings.
        self.learner.delay = self.last*.001
        result = self.learner.drop(record)
        measurement = measure(record,self.learner.model['lever'])
        event = dict(last=self.last,smooth=self.smooth,measurement=measurement,feedback=result)
        if measurement:
            self.last = measurement['ms']
            self.smooth = .5*(self.smooth+self.last)
        return event


def main():
    p = argparse.ArgumentParser(description='Estimate visible motion lag on saved Ready v3 records')
    p.add_argument('drops',type=Path)
    p.add_argument('--json',action='store_true')
    args = p.parse_args()
    try:
        paths = sorted(args.drops.glob('*.json'))
        if not paths:
            raise ValueError('Expected a folder of Ready v3 JSON files')
        session = History()
        rows = [session.observe(json.loads(path.read_bytes())) for path in paths]
    except (ValueError,TypeError,KeyError,OSError,IndexError,AttributeError) as e:
        p.error(str(e))
    notice = core.NOTICE+' Apparent motion lag includes paddle flex and perspective.'
    if args.json:
        print(json.dumps(dict(notice=notice,rows=rows),allow_nan=False))
    else:
        print(notice)
        for j,r in enumerate(rows,1):
            m = r['measurement']
            print(j,'prior ms',r['last'],'observed ms',m['ms'] if m else '-',
                  'fit correlation',round(m['correlation'],3) if m else '-',r['feedback']['state'])


if __name__=='__main__':
    main()
