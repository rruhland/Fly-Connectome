"""CL1761. Separate local exposure pace from receipt timing."""
import json
from pathlib import Path

import numpy as np

from . import strike_revision as common
from .strike_revision import base, study

ROOT = Path('artifacts/cl1761_exposure_pace')
OPTICS = ROOT.parent/'cl666_motion_frame/results.json'
MOTION = np.array(json.loads(OPTICS.read_bytes())['symmetric'])
# CL997 supplies the same 40 ms age in every recorded flight here.
AGE = .040
MODES = ('original','learn','fixed','phase','velocity','reverse')


class Pace:
    def __init__(self):
        self.t, self.n, self.arc = [], [], []

    def add(self, mark):
        if mark is None:
            return
        time = mark['t']
        if self.t:
            dt = time-self.t[-1]
            if dt <= 0:
                raise ValueError('Expected strictly increasing observations')
            gap = max(1, int(np.floor(dt/self.period()+.5)))
            self.n.append(self.n[-1]+gap)
        else:
            self.n.append(0)
        self.t.append(time)
        if self.arc and (time-self.arc[-1]['t']>.085 or mark['vz']-self.arc[-1]['vz']>.65):
            self.arc = []
        self.arc = self.arc[-5:]+[mark]

    def period(self):
        if len(self.n)<2:
            return 1/30
        x = np.array(self.n)-np.mean(self.n)
        y = np.array(self.t)-np.mean(self.t)
        # A 12-interval baseline at nominal rate regularizes the slope.
        return float((x@y+144./30)/(x@x+144.))

    def times(self, fixed=False):
        n = np.array(self.n[-13:])
        period = 1/30 if fixed else self.period()
        return ((n-n.mean())*period+np.mean(self.t[-13:]))[-len(self.arc):]

    def corrections(self):
        original = np.array([m['t'] for m in self.arc])
        z = np.array([[m['y'],m['z']] for m in self.arc])
        if len(original)<3:
            return None
        host = crossing(original,z)
        learned = crossing(self.times(),z)
        fixed = crossing(self.times(True),z)
        if any(v is None for v in (host,learned,fixed)):
            return None
        phase = self.times()[-1]-original[-1]
        d = learned-host
        return np.array([0.,d,fixed-host,phase,d-phase,-d])


def crossing(t, values):
    """Reconstruct the original CL718 arrival fit on supplied timestamps."""
    time = t-t.mean()
    half = time*time/2
    slope = values.T@time/(time@time)
    u = min(np.linalg.norm(slope)*4,len(MOTION)-1)
    j = min(int(u),len(MOTION)-2)
    row = MOTION[j]+(MOTION[j+1]-MOTION[j])*(u-j)
    g = row[3]+slope[1]*row[0]
    w = slope[1]-g*(time@half)/(time@time)
    v = w+g*time[-1]
    gap = values[:,1].mean()+w*time[-1]+g*(half[-1]-half.mean())-.026
    disc = v*v-2*g*gap
    if disc <= 0:
        return None
    root = np.sqrt(disc)
    delta = 2*gap/(root-v) if v<0 else (-root-v)/g
    return t[-1]-AGE+delta if 0 < delta < 14/30 else None


def observe(trace):
    pace = Pace()
    for i,t in enumerate(trace):
        if t['stopped']:
            break
        for m in t['obs']['samples']:
            pace.add(m)
        a = t['effect']
        if t['choice'] and a['n']==1 and a['request'] and a['ratio'] is not None:
            d = pace.corrections()
            expected = a['request']['time']
            assert abs((expected-t['obs']['now']-.5)*30-t['choice']['originalH']) < 1.e-8
            reproduced = None
            if d is not None:
                arc = np.asarray([[v['t'], v['y'], v['z']] for v in pace.arc])
                reproduced = crossing(arc[:,0],arc[:,1:])
            return dict(i=i, interval=pace.period(), marks=len(pace.t), arc=len(pace.arc),
                        expected=expected-.5, matched=reproduced is not None and
                        bool(abs(reproduced-expected) < 1.e-8),
                        dt=d if d is not None else np.zeros(len(MODES)), supported=d is not None)
    return None


def optical(trace, start):
    # Independent later observation. Extrapolate the first clear descending
    # sample to the original 26 mm reference on the player's stamp convention.
    for t in trace[start+1:]:
        if t['stopped']:
            break
        for m in t['obs']['samples']:
            if m and m['vz']<-.4 and m['z']>=.026:
                g = -MOTION[0,3]
                v = -m['vz']
                return m['t']-.5-AGE+(np.sqrt(v*v+2*g*(m['z']-.026))-v)/g
    return None


def evaluate(panel, f, row):
    assert row['delay_ms'] == AGE*1000
    record = dict(panel=panel, seed=f['seed'], offer=f['offer'])
    info = observe(row['trace'])
    actual = row['contacts'][1]['time'] if len(row['contacts'])>1 else None
    if info is None:
        return dict(record, actual=actual, info=None, error=None, optical=None)
    t = info['expected']+info['dt']
    seen = optical(row['trace'], info['i'])
    safe = actual is not None and actual > row['trace'][info['i']]['obs']['now']
    return dict(record, actual=actual, info=info, after=safe, seen=seen,
                error=1000*(t-actual) if safe else None,
                optical=1000*(t-seen) if seen is not None else None)


def summary(rows):
    def metrics(key):
        e = np.array([r[key] for r in rows if r[key] is not None])
        if not len(e):
            return dict(n=0)
        return dict(n=len(e), mae=abs(e).mean(0), bias=e.mean(0),
                    better=(abs(e)<abs(e[:,:1])-1e-6).sum(0),
                    worse=(abs(e)>abs(e[:,:1])+1e-6).sum(0))
    marks = [r['info'] for r in rows if r['info']]
    return dict(n=len(rows), revisions=len(marks), supported=sum(s['supported'] for s in marks),
                matched=sum(s['matched'] for s in marks), error=metrics('error'), optical=metrics('optical'))


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), OPTICS, Path(study.__file__),
             Path(common.__file__), study.MARGIN, Path(study.ref.__file__),
             Path(__file__).with_name('continuous_ready.cjs'),
             Path(__file__).with_name('exposure_motor.cjs')]
    rows = [evaluate(n,f,z) for n,f,z in study.streams(files)]
    stats = {name:summary(part) for name,part in [('all',rows), ('recent',rows[72:]),
             ('new',rows[120:]), ('first',[r for r in rows if not r['offer']])]}
    for p in sorted(set(r['panel'] for r in rows)):
        stats[str(p)] = summary([r for r in rows if r['panel']==p])
        stats['omit'+str(p)] = summary([r for r in rows if r['panel']!=p])
    common.write(ROOT, dict(rows=rows,stats=stats,modes=MODES),files)


if __name__ == '__main__':
    main()
