"""CL890. Can prior public revisions predict the slope of impact speed errors?"""
from hashlib import sha256
import gzip
import json
from math import ceil
from pathlib import Path
from time import process_time

import numpy as np

from . import rebound_power as source

ROOT = Path('artifacts/cl890_arrival_covariation')
BALLISTIC = source.prev.G/2
NAMES = ('learned','ballistic','reverse','zero')


class Slope:
    def __init__(self):
        self.mass, self.total, self.n = (1/30)**2, 0., 0

    def observe(self, dt, dv):
        self.mass += dt*dt
        self.total += dt*dv
        self.n += 1

    def read(self):
        return self.total/self.mass


def lessons(trace, memory):
    # Keep only the public motor request and its later optical confirmation.
    pending = {}
    previous = None
    origin = trace[0]["obs"]["now"]
    for t in trace:
        if not t['started'] or t['stopped']:
            continue
        now = t["obs"]["now"]-origin
        e = t['effect']
        n = e['n']
        if n in pending and e['label']:
            r = pending[n]
            assert previous and previous['incoming'] == e['label']['incoming']
            assert now > previous['time'] and now > r['at']
            dt = previous['time']-r['time']
            dv = -previous['incoming']-r['speed']
            r.update(confirmation=now,dt=dt,dv=dv)
            memory.observe(dt,dv)
        previous = e['request']
        cue = t['opening'] if n==0 else e['cue']
        j = n+2
        if j<=3 and cue and t['readout'] and j not in pending and cue['time']-now>=5/30:
            assert abs(t['readout']['h']-30*(cue['time']-now))<1e-8
            pending[j] = dict(at=now, time=cue['time'], speed=cue['rise'],
                               origin=origin, learned=memory.read(), prior=memory.n, contact=j)
    return list(pending.values())


def steps(t):
    # CL703 fires gravity on the first piece when a 600 Hz interval splits.
    return ceil(600*t-1e-8)


def actual(r, contacts):
    j = r['contact']-1
    if j>=len(contacts):
        return None
    a,b = contacts[j-1:j+1]
    v = (steps(b['time'])-steps(a['time']))*9.81/600-a['outgoing'][2]
    return dict(dt=b["time"]-r["origin"]-r["time"],dv=v-r['speed'],lead=b["time"]-r["origin"]-r["at"])


def evaluate(rows):
    def assess(key):
        def err(r):
            v = r if key=='public' else r['actual']
            b = r['learned']
            return np.abs(v['dv']-v['dt']*np.array([b,BALLISTIC,-b,0.]))
        by_drop = {}
        for r in rows:
            by_drop.setdefault(r['seed'],[]).append(err(r))
        if len(by_drop)<2:
            return None
        errors = np.array([np.mean(v,axis=0) for v in by_drop.values()])
        mean = errors.mean(0)
        gain = errors-errors[:,:1]
        without = (gain.sum(0)-gain.max(0))/(len(by_drop)-1)
        return dict(mae=dict(zip(NAMES,mean.tolist())),without_best=dict(zip(NAMES,without.tolist())),
                    passed=bool(mean[0]<=.9*min(mean[1],mean[3]) and min(without[1],without[3])>0))
    return dict(offers=len({r['seed'] for r in rows}), n=len(rows), public=assess('public'),
                independent=assess('actual'))


def score(rows):
    ready = [r for r in rows if 'dv' in r and r['actual'] is not None]
    later = [r for r in ready if r['prior']]
    panels = dict(later=evaluate(later), first=evaluate([r for r in ready if not r['prior']]),
                  second=evaluate([r for r in later if r['contact']==2]),
                  third=evaluate([r for r in later if r['contact']==3]))
    passed = len(later)>=12 and all(panels['later'][k] and panels['later'][k]['passed']
                                     for k in ('public','independent'))
    return dict(panels=panels,passed=passed,proposed=len(rows),labeled=sum('dv' in r for r in rows))


def main():
    start = process_time()
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(source.__file__),source.prev.SCALE,
             Path('scripts/continual/causal_impact.cjs'),Path('scripts/continual/flexible_desk.py')]
    rows = []
    for g in range(4):
        memory = Slope()
        files.append(source.path(g))
        with gzip.open(source.path(g)) as f:
            plain = [r for r in json.load(f) if r['role']=='plain']
        assert len(plain)==7
        for offer in plain:
            for r in lessons(offer['trace'],memory):
                rows.append(dict(r,g=g,seed=offer['seed'],actual=actual(r,offer['contacts'])))
    d = score(rows)
    print(d['panels']['later'],d['passed'],d['proposed'],d['labeled'])
    d.update(rows=rows,hashes={str(p.resolve().relative_to(Path.cwd())):
                              sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
