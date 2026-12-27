"""CL1685. Read-only optical and encoder prefix calculations. Units are mm and ms."""
from dataclasses import dataclass
from itertools import product
from math import sqrt

from .grant_clock import Position, times as opening_times

G = .00981
TICK = 1000/30
AGES = (10.,40.,70.)
PERIOD = 33.28


@dataclass(frozen=True)
class Frame:
    slot: int
    stamp: float
    read: float
    gap: float | None
    kept: bool
    wrist: bool


def mark(i, r):
    stamp, read = float(r['frame_ms']), float(r['read_ms'])
    if stamp>read:
        raise ValueError('Exposure not delivered')
    gap = float(r['gap_r']) if r['gap_r'] and r['dx_r'] and r['face']=='1' else None
    kept = (gap is not None and r['retained']==r['point']=='1'
            and .65<float(r['ball_radius_ratio'] or 0)<1.45)
    return Frame(i,stamp,read,gap,kept,r['wrist']=='1')


def observations(frames, accepted=True):
    previous = []
    for x in frames:
        if previous and (x.stamp<=previous[-1].stamp or x.read<previous[-1].read):
            raise ValueError('Frames out of order')
        if x.read>=0 and x.gap is not None and (x.kept or not accepted):
            yield x
        previous[:] = [x]


def cues(frames, accepted=True):
    """First confirming point, then the next retained point. Do not repair a broken pair."""
    points = iter(observations(frames,accepted))
    a, low = None, None
    for p in points:
        if a and low.gap < min(3.8, a.gap, p.gap):
            if p.stamp-low.stamp > 85:
                return
            yield (a,low,p)
            q = next(points,None)
            if q and q.stamp-p.stamp<=85:
                yield (a,low,p,q)
            return
        a,low = low,p


def labels(frames, accepted):
    """Retrospective only. Tags include the time confirming each low."""
    s = list(observations(frames,accepted))
    return [(q.stamp,p.read) for a,q,p in zip(s,s[1:],s[2:])
            if q.gap < min(3.8, a.gap, p.gap)][:2]


def activated(frames):
    held = []
    for x in frames:
        if x.read>0:
            break
        if x.kept:
            held.append(x)
    return held


def lift_at(t, motion):
    """No extension before the first encoder measurement or past the current read."""
    for i,(stamp,lift) in enumerate(motion):
        if stamp==t:
            return lift
        if stamp>t:
            if i==0:
                return None
            old, height = motion[i-1]
            return height + (lift-height)*(t-old)/(stamp-old)
    return None


def fall_time(z,v):
    disc = v*v+2*G*z
    if disc<0:
        return None
    delay = (v+sqrt(disc))/G
    return delay if delay>0 else None


def predict(marks, motion, start, *, age=40., scale=20., even=False,
            errors=(0.,0.,0.), static=False):
    """Run on either a first rise triple or a two-mark quadruple."""
    if len(marks) not in (3,4) or any(not t.kept for t in marks):
        raise ValueError('Require a retained rise prefix')
    low, p, q = marks[1],marks[-2],marks[-1]
    if start.read!=0 or not start.kept:
        raise ValueError('Require an accepted activation point')
    prefix = [(t,z) for t,z in motion if t<=q.read]
    if not prefix or prefix[-1][0]!=q.read:
        raise ValueError('Read does not match encoder clock')
    if not all(a[0]<b[0] for a,b in zip(prefix,prefix[1:])):
        raise ValueError('Unordered motion')

    def stamp(x):
        return q.stamp-PERIOD*(q.slot-x.slot) if even else x.stamp

    def height(x,e):
        face = 0. if static else lift_at(stamp(x)-age,prefix)
        return None if face is None else face+scale*x.gap+e

    dt = q.stamp-stamp(p)
    if dt<=0 or p.read>q.read or low.read>p.read:
        raise ValueError('Unordered positions')
    z0 = height(low,errors[0])
    z1,z2 = height(p,errors[1]),height(q,errors[2])
    if z1 is None or z2 is None:
        return None,None
    velocity = (z2-z1)/dt-G*dt/2
    target = (0. if static else prefix[-1][1])+low.gap*scale+errors[0]
    delay = fall_time(z2-target,velocity)
    forecast = None if delay is None else q.stamp+delay
    into = (65*G)**2+2*G*scale*max(0.,start.gap-2.)
    out = None if z0 is None else velocity**2+2*G*(z2-z0)
    ratio = None if out is None or out<0 else sqrt(out/into)
    return forecast,ratio


def estimate(frames, motion):
    """No labels, previous commands or current and future phase choices."""
    initial = activated(frames)
    if not initial:
        return {}
    first = initial[-1]
    _,current = opening_times(Position(first.stamp,first.read,first.gap,True))
    out = dict(grant=current, fixed=350.)
    for marks in cues(frames):
        out['interval'] = marks[1].stamp+250.
        out['one' if len(marks)==3 else 'two'] = predict(marks,motion,first)[0]
        if len(marks)==4:
            out['static'] = predict(marks,motion,first,static=True)[0]
            out['ratio'] = predict(marks,motion,first)[1]
    return out


def stresses(marks, motion, first):
    times,rates = [],[]
    for age,scale,even in product(AGES,(16.,20.,24.),(False,True)):
        for errors in product((-2.,0.,2.),repeat=3):
            prediction, ratio = predict(marks,motion,first,age=age,scale=scale,even=even,errors=errors)
            times.append(prediction)
            rates.append(ratio)
    return times,rates


class Correction:
    """Average errors learned solely from earlier completed, accepted pairs."""
    def __init__(self):
        self.total,self.n = 0.,0

    def read(self, forecast):
        delta = self.total/max(1,self.n)
        return (None,None) if forecast is None else (forecast+delta,forecast-delta)

    def finish(self, forecast, retained, end):
        if forecast is None or len(retained)<2:
            return
        if retained[1][1]>end:
            raise ValueError('Label not yet confirmed')
        self.total += retained[1][0]-forecast
        self.n += 1
