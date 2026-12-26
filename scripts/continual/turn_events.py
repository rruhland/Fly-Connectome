"""CL1171. Localize rapid reversals in existing paired joint traces."""
from collections import Counter
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import paired_turns as paired,remount_play as switched,mount_reserve as fixed
from .remount_play_score import base,sim,STEP

ROOT = Path('artifacts/cl1171_turn_events')


def turns(position):
    v = np.diff(position)*30.
    times = np.flatnonzero(abs(v)>3.)
    changes = [int(j+1) for i,j in zip(times,times[1:]) if v[i]*v[j]<0]
    rapid = [b for a,b in zip(changes,changes[1:]) if b-a<=3]
    assert paired.changes(position)==dict(turns=len(changes),fast=len(rapid))
    return changes,rapid


def inspect(block,contacts):
    measured,issued = [np.asarray([t[k] for t in block]).T for k in ('measured','issued')]
    events = []
    fast = Counter()
    for name,q,u in zip(paired.motion.AXES,measured,issued,strict=True):
        _,rapid = turns(q)
        sent,flips = turns(u)
        fast[name] += len(flips)
        for j in rapid:
            i = block[j]['i']
            phase = sum(c['time']<=i/30 for c in contacts)
            sign = int(np.sign(q[j]-q[j-1]))
            same = [j-b for b in sent if 0<=j-b<=4 and (u[b]-u[b-1])*sign>0]
            steps = np.rint(np.diff(u[j-3:j+1])/STEP).astype(int).tolist()
            events.append(dict(axis=name,i=i,after=phase,lag=min(same,default=None),steps=steps,
                               at_limit=bool(np.max(abs(u[j-3:j+1]))>=34*STEP)))
    return events,fast


def localize(a,b,comparison):
    out = {}
    for k,rows,other in (('grip',a,b),('wide',b,a)):
        events,seconds,fast = [],0.,Counter()
        for r,s in zip(rows,other,strict=True):
            assert r['seed']==s['seed']
            left,right = paired.extract(r),paired.extract(s)
            n = min(len(left),len(right))
            if not n:
                continue
            seconds += (n-1)/30
            changes,count = inspect(left[:n],r['contacts'])
            events.extend(dict(e,seed=r['seed']) for e in changes)
            fast.update(count)
        ref = comparison['motion'][k]
        assert abs(seconds-ref['seconds'])<1e-10 and abs(len(events)-seconds*ref['fast'])<1e-9
        axes = Counter(e['axis'] for e in events)
        for axis in paired.motion.AXES:
            assert abs(axes[axis]-seconds*ref['rates'][axis]['fast'])<1e-9
        out[k] = dict(events=events,seconds=seconds,measured=len(events),issued=sum(fast.values()),
                      commands=dict(fast),axes=dict(axes),after=dict(Counter(e['after'] for e in events)),
                      at_limit=sum(e['at_limit'] for e in events),
                      matched=sum(e['lag'] is not None for e in events))
    return out


def read(module,k):
    return [r for g in range(4) for r in sim.play.read(module.path(g))
            if r['role']==k and r['level'] is not None]


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(paired.__file__)}
    out = {}
    for name,study,other in [('fixed',fixed,fixed.panel),('switch',switched,switched)]:
        source = study.ROOT/'results.json'
        result = json.loads(source.read_text())
        files.update([source,*map(Path,result['pins'])])
        comparison = result['contrasts']
        if name=='fixed':
            comparison = comparison['grip']
        out[name] = localize(read(study,'grip'),read(other,'wide'),comparison['wide'])
        for k,s in out[name].items():
            print(name,k,{j:v for j,v in s.items() if j!='events'})
    base.save(ROOT,files,dict(panels=out),{},{},[],process_time()-start)


if __name__=='__main__':
    main()
