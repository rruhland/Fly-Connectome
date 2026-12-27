"""CL1729. Angular sensitivity under a per-flight horizontal RMS budget."""
from math import atan, degrees, radians, sqrt, tan
from statistics import median

import numpy as np

from . import resting_pitch, desk_impulse, desk_rise, grant_clock


def detrend(t, x):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(t) < 3 or np.any(np.diff(t) <= 0) or not np.all(np.isfinite(t+x)):
        raise ValueError("Need at least three ordered observations")
    t = t-t.mean()
    return x-x.mean()-t*((t@x)/(t@t))


def precision(t, x, y, budget=2.):
    """Constrain slopes x = a + b t + k y + error after eliminating a and b."""
    u, v = detrend(t, x), detrend(t, y)
    q = float(np.sqrt(np.mean(v*v)))
    if q < 1.e-9:
        return None
    k = float((u@v)/(v@v))
    error = float(np.sqrt(np.mean((u-k*v)**2)))
    angle = -degrees(atan(k))
    lo = hi = None
    if error <= budget:
        dk = sqrt(budget**2-error**2)/q
        lo, hi = -degrees(atan(k+dk)), -degrees(atan(k-dk))
    separation = min(q*abs(k+tan(radians(angle+delta))) for delta in (-1., 1.))
    return dict(angle=angle, q=q, error=error, lo=lo, hi=hi, mm_per_degree=separation)


def segments(records, kept):
    marks = [desk_rise.mark(i, r) for i, r in enumerate(records)]
    a, b = grant_clock.labels(marks, accepted=kept)
    visible = [m for m in marks if m.gap is not None and (not kept or m.kept)]
    return dict(down=[m for m in visible if a is not None and m.stamp < a],
                arc=[m for m in visible if b is not None and a < m.stamp < b])


def measure(points, records, trace, age=None, sign=1):
    samples = []
    for m in points:
        dx, dz = 0., 0.
        if age is not None:
            dx, dz = desk_impulse.position(trace, m.stamp-age, m.read)
        x = 20.*float(records[m.slot]['dx_r']) + sign*dx
        y = -20.*m.gap - dz
        samples.append((m.slot, m.stamp/1000, x, y, 20., 0.))
    result = dict(n=len(samples))
    if len(samples) < 3:
        return result
    times = np.array(samples).T
    result.update(precision(times[1], times[2], times[3]))
    for name, even in (('regular', True), ('stamped', False)):
        pair = resting_pitch.component(samples, 20., even)
        result[name] = -degrees(atan(pair[0]/pair[1])) if pair else None
    return result


def desk(records, encoders):
    trace = []
    for row in encoders:
        q = [float(row[f'enc_{a}_deg']) for a in ('shoulder', 'elbow', 'wrist')]
        trace.append((float(row['read_ms']), sum(v*w for v, w in
                      zip(q, desk_impulse.TANGENT, strict=True)), float(row['lift_mm'])))
    out = {}
    for k, frames in [('raw', False), ('kept', True)]:
        out[k] = {}
        for name, points in segments(records, frames).items():
            results = dict(relative=measure(points, records, trace))
            for sign in (1, -1):
                for age in (10, 40, 70):
                    results[f'{sign}@{age}'] = measure(points, records, trace, age, sign)
            out[k][name] = results
    return out


def compare(row, target):
    def infer(parts):
        return (-degrees(atan(sum(a for a,b in parts)/sum(b for a,b in parts)))
                if parts else None)
    frames, full, relative = row['detections'], [], []
    for marks, radius in resting_pitch.flights(frames):
        shifted = []
        for i, stamp, x, y, r, _ in marks:
            u, v, _ = frames[i]['face']
            shifted.append((i, stamp, x-u, y-v, r, 0.))
        a = resting_pitch.component(marks, radius, False)
        b = resting_pitch.component(shifted, radius, False)
        full.append(a)
        relative.append(b)
    common = [(a,b) for a,b in zip(full, relative, strict=True) if a and b]
    results = dict(full=infer([a for a in full if a]), relative=infer([a for a in relative if a]),
                   shared_full=infer([a for a, b in common]), shared_relative=infer([b for a, b in common]))
    assert results['full'] == target['lesson']['curve']
    lev = row['leveling']
    errors = {k:abs(lev['raw']['angle']-lev['angle']-v-target['actual']) if v is not None else None
              for k,v in results.items()}
    return dict(seed=row['seed'], angles=results, errors=errors)


def support(records, mode, arc, method):
    points = [r[mode][arc][method] for r in records]
    active = [p for p in points if p['n']>=3]
    fits = [p for p in active if p.get('stamped') is not None]
    directions = [p['stamped'] for p in fits]
    bands = [p for p in active if p['lo'] is not None]
    lo, hi = (max(p['lo'] for p in bands), min(p['hi'] for p in bands)) if bands else (None,None)
    return dict(marks=[p['n'] for p in points], count=len(active), supported=len(fits),
                median=median(directions) if directions else None,
                angles=directions, fit=len(bands), intersection=[lo, hi] if lo is not None and lo<=hi else None,
                span=median(p['hi']-p['lo'] for p in bands) if bands else None,
                sensitivity=median(p['mm_per_degree'] for p in active) if active else None)
