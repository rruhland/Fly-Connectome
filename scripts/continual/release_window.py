"""CL1625. Consume observations in time order, never revisiting a rejected cue."""
from collections import deque
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import swept_support_score as score,release_identity as envelope
from .swept_support_score import sense

ROOT = Path('artifacts/cl1625_release_window')
ROLES = ('full','no_acceleration','no_envelope','motion','fixed','instant')


class Flight:
    def __init__(self):
        self.last = -np.inf
        self.samples = deque(maxlen=5)
        self.fall = self.cue = None
        self.origin = None
        self.decided = {}
        self.trace = []

    def read(self,item,seen):
        now,t,b = item['read'],item['stamp'],item['mark']
        if not self.last<t<=now:
            raise ValueError('Out of order')
        self.last = t
        if seen and self.cue is None:
            self.cue = t
        if self.cue is not None and t-self.cue>.080:
            return
        if b is None or b[2]<8.:
            self.samples.clear()
            return
        self.samples.append((t,b))
        if len(self.samples)==5 and t-self.samples[0][0]<=.21:
            x = np.array([a[1] for a in self.samples])
            m = np.median(x,0)
            if np.ptp(x[:,:2],axis=0).max()<.18*m[2]:
                self.origin = m
                self.fall = envelope.Fall(t,m)
        if self.fall is None:
            return
        self.fall.observe(t,list(b))
        point = item['support']
        if self.cue is None or point is None or point['d']<1.25:
            return
        np.testing.assert_allclose(point['origin'],self.origin,atol=1.e-8,rtol=0)
        v = acceleration = None
        if len(self.samples)>=3:
            a,x = self.samples[-3]
            c,y = self.samples[-2]
            if .012<=t-c<=.085 and .012<=c-a<=.085:
                k = .02/self.origin[2]
                v = k*(b[1]-y[1])/(t-c)
                previous = k*(y[1]-x[1])/(c-a)
                acceleration = 2.*(v-previous)/(t-a)
        choices = sense.decisions(point)
        valid = self.fall.violation is None
        self.trace.append(dict(t=t,read=now,v=v,acceleration=acceleration,valid=valid))
        for key in ROLES:
            if key in self.decided or key=='instant' and self.cue!=t:
                continue
            if not valid and key!='no_envelope':
                self.decided[key] = None
                continue
            if key!='motion':
                m = 'fixed' if key=='fixed' else 'local'
                if not choices[m+'_veto']:
                    self.decided[key] = None
                    continue
                if not choices[m] or any(m not in a for a in point['flanks']):
                    continue
            if v is None or v<.28 or acceleration<3. and key!='no_acceleration':
                continue
            self.decided[key] = now


def trial(r):
    flight = Flight()
    for z in r['features']:
        flight.read(z,z['stamp']==r['ready_stamp'])
    out = {k:flight.decided.get(k) for k in ROLES}
    out.update(ready=r['ready'],research=r['research'],local=score.outcomes(r,'ready')['local'])
    return dict(seed=r['seed'],kind=r['kind'],trace=flight.trace,times=out,
                release=r['release'],deadline=r['deadline'])


def summary(rows):
    stats = {}
    for mode in rows[0]['times']:
        cues = [r['times'][mode] for r in rows]
        outcomes = [score.grade(r,t) for r,t in zip(rows,cues)]
        timely = [(r,t) for r,t,s in zip(rows,cues,outcomes) if s=='timely']
        leads = [1000*(r['deadline']-t) for r,t in timely]
        delays = [1000*(t-r['times']['ready']) for r,t in timely if r['times']['ready'] is not None]
        stats[mode] = dict(timely=len(timely),late=outcomes.count('late'),
               wrong=[[r['seed'],r['kind']] for r,s in zip(rows,outcomes) if s=='false'],
               wins=[[r['seed'],r['kind']] for r,t in timely],
               lead=float(np.median(leads)) if leads else None,delays=delays)
    return stats


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),*(Path(m.__file__) for m in (envelope,sense,score))]
    rows = []
    for g in range(8):
        f = score.ROOT/f'room-{g}.json.gz'
        files.append(f)
        rows.extend(trial(r) for r in json.loads(gzip.decompress(f.read_bytes()))['rows'])
    stats = summary(rows)
    for m,k in stats.items():
        print(m,k['timely'],k['late'],len(k['wrong']),k['lead'])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows,stats=stats,pins=pins,cpu=process_time()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
