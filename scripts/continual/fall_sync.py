"""CL1031. Estimate a relative clock from the first shared object motion."""
import json
from pathlib import Path
from statistics import mean,median
from time import process_time

import numpy as np

from . import changing_clock as run
from .camera_carry_score import load,sim,score

ROOT = Path('artifacts/cl1031_fall_sync')
NAMES = ('adjusted','raw','wrong','carry','initial')


class Descent:
    """Image-only time of departure, up to a view-dependent bias."""
    def __init__(self):
        self.stamp = -np.inf
        self.origin = []
        self.start = self.time = None
        self.points = []

    def add(self,stamp,ball):
        if stamp<=self.stamp or ball is None or self.time is not None:
            return
        self.stamp = stamp
        y = ball[1]
        if len(self.origin)<5:
            self.origin.append(y)
            return
        dy = y-median(self.origin)
        if dy<=1.5 or dy>85:
            return
        if self.start is None:
            self.start = stamp
        if stamp-self.start>.12:
            return
        self.points.append((stamp,dy))
        if dy<16 or len(self.points)<2:
            return
        t,y = np.array(self.points).T
        dt = t-t[0]
        h = np.sqrt(y)
        slope = float((dt-dt.mean())@h/np.sum((dt-dt.mean())**2))
        if 40<=slope<=95:
            self.time = t[0]+dt.mean()-h.mean()/slope


def stream(trace,detections,offset=0.):
    side,wrist = Descent(),Descent()
    marks = iter(detections)
    for t in trace:
        now = t['obs']['now']+offset
        for s,_ in t['obs']['frames']:
            m = next(marks)
            g = m['gate']
            assert g['stamp']==s and g['read']==t['obs']['now'] and s+offset<=now
            side.add(s+offset,m['ball'])
            w = m['wrist']
            if w:
                assert w['stamp']+offset<=now
                wrist.add(w['stamp']+offset,w['ball'])
        dt = None if side.time is None or wrist.time is None else float(1000*(side.time-wrist.time))
        yield dt,side.start is not None and now-side.start>=.35


def difference(r,offset=0.):
    previous = None
    for t,(dt,expired) in zip(r['trace'],stream(r['trace'],r['detections'],offset),strict=True):
        active = t['opening'] is not None or t['issued']!=r['prefix']['origin']
        if active or expired:
            return dict(early=previous,deadline=dt,tick=t['i'],active=active)
        previous = dt
    return dict(early=previous,deadline=previous,tick=None,active=False)


def corrections(dt,bias,initial,carry):
    values = dict.fromkeys(NAMES,carry)
    values['initial'] = initial
    if dt is not None:
        def clip(delta):
            return max(20.,min(80.,initial+delta))
        values.update(raw=clip(dt),wrong=clip(-dt),adjusted=clip(dt-bias))
    return values


def grade(data):
    def summary(rows,when):
        return dict(n=len(rows),seen=sum(r['obs'][when] is not None for r in rows),
                    **{k:mean(abs(r[when][k]-r['actual']) for r in rows) if rows else None for k in NAMES})
    def panel(when):
        a = [r for r in data if 0<r['j']<12]
        parts = dict(all=summary(a,when),changed=summary([r for r in a if r['change']],when),
                     same=summary([r for r in a if not r['change']],when),
                     active=summary([r for r in a if r['obs']['active']],when),
                     quiet=summary([r for r in a if not r['obs']['active']],when),
                     held=summary([r for r in data if r['j']==12],when))
        omit = [summary([r for r in a if r['g']!=g],when) for g in range(4)]
        same = parts['same']
        checks = {k:dict(coverage=parts['changed']['seen']>=8,
                         gain=all(s[k]<min(s['carry'],s['initial']) for s in (parts['all'],parts['changed'])),
                         omit=all(s[k]<s['carry'] for s in omit),stable=same[k]<=same['carry']+1)
                  for k in ('adjusted','raw')}
        return dict(parts=parts,omit=omit,checks=checks)
    return {k:panel(k) for k in ('early','deadline')}


def main():
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__)}
    old = load(run.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    data = []
    grades = iter(old['ages']['adapt'])
    for g in range(4):
        rows = [r for r in sim.play.read(run.path(g)) if r['role']=='adapt']
        initial = rows[0]['delay_ms']
        bias = 0.
        for r in rows:
            obs = difference(r)
            out = {k:corrections(obs[k],bias,initial,r['delay_ms']) for k in ('early','deadline')}
            if not r['offer']:
                bias = obs['deadline'] or 0.
            v = next(grades)
            assert v['seed']==r['seed']
            data.append(dict(v,obs=obs,**out))
    result = dict(data=data,**grade(data),cpu=process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k in ('early','deadline'):
        print(k,result[k]['checks'],result[k]['parts'])
    print(result['cpu'])


if __name__=='__main__':
    main()
