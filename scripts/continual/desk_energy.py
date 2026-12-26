"""CL1522. Profile apparent restitution from relative image gaps. Offline only."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from statistics import median
import subprocess

import numpy as np

from . import desk_landmarks as eye

ROOT = Path('artifacts/cl1522_desk_energy')
LEVELS = (.40, .46, .50, .565, .62, .66, .68, .69, .72, .75, .78, .84, .90)
CLOCKS = ('stamp', 'equal')
LEVER = np.array([-4.935509953355506, -5.402940663393266, -4.153562072358399])


def residual(x, y):
    """Fit y = clearance + x * closing speed, with clearance in [18,34] mm."""
    mx, my = x.mean(axis=-1), y.mean(axis=-1)
    cov = ((x-mx[..., None])*(y-my[..., None])).sum(axis=-1)
    var = ((x-mx[..., None])**2).sum(axis=-1)
    speed = np.maximum(0., cov/var)
    clearance = np.clip(my-speed*mx, 18., 34.)
    rest = y-clearance[..., None]
    speed = np.maximum(0., (rest*x).sum(axis=-1)/(x*x).sum(axis=-1))
    return np.sqrt(((rest-speed[..., None]*x)**2).mean(axis=-1))


def profile(window, readings):
    """Public low and three successive frame slots on either side."""
    if len(window) != 7 or any(p.gap is None for p in window):
        return None
    stamp, now, gap = np.array([(p.frame, p.read, 20*p.gap) for p in window]).T
    if np.any(np.diff(stamp) <= 0) or np.any(np.diff(stamp) > 85):
        return None
    t, z = np.array(readings).T
    out = {}
    for clock in CLOCKS:
        frames = stamp if clock == 'stamp' else stamp[3]+33.28*np.arange(-3, 4)
        times = frames[None, :]-np.array([10, 40, 70])[:, None]
        times = times[(times <= now+1e-7).all(axis=1) & (times[:, -1] <= t[-1])]
        if not len(times):
            return None
        impact = times[:, 3, None]+np.arange(-24, 25, 2)
        face = (np.interp(impact+33, t, z)-np.interp(impact-33, t, z))/66
        dt = times[:, None, :]-impact[:, :, None]
        y = gap+np.interp(times, t, z)[:, None, :]-np.interp(impact, t, z)[:, :, None]+.004905*dt**2
        x = np.maximum(-dt[:, :, None, :], dt[:, :, None, :]*np.asarray(LEVELS)[:, None])
        v = face[:, :, None]+np.array([0., -.1, -.05, .05, .1])
        adjusted = y[:, :, None, :]-v[:, :, :, None]*dt[:, :, None, :]
        errors = residual(x[:, :, None, :, :], adjusted[:, :, :, None, :])
        out[clock] = dict(rigid=errors[:, :, 0].min(axis=(0, 1)).tolist(),
                          stress=errors.min(axis=(0, 1, 2)).tolist())
    return out


def analyze(frames, readings):
    active = [(i, m) for i, m in enumerate(frames)
              if m.read >= 0 and m.gap is not None and m.dx is not None]
    lows = [i for (_, left), (i, x), (_, right) in zip(active, active[1:], active[2:])
            if x.gap < min(3.8, left.gap, right.gap)][:2]
    return [dict(low=frames[i].frame, scores=profile(frames[max(0, i-3):i+4], readings))
            for i in lows]+[None]*(2-len(lows))


def recording(pins):
    def read(name):
        source = eye.DESK.replace('optical.csv', name+'.csv')
        data = subprocess.check_output(['git', 'show', source])
        pins[source] = sha256(data).hexdigest()
        return list(csv.DictReader(data.decode().splitlines()))
    optical, motion = read('optical'), read('readings')
    for key in range(51, 59):
        frames = [eye.Mark(float(r['frame_ms']), float(r['read_ms']),
                           float(r['gap_r']) if r['gap_r'] else None,
                           float(r['dx_r']) if r['dx_r'] else None)
                  for r in optical if int(r['id']) == key]
        readings = [(float(r['read_ms']), float(r['lift_mm'])) for r in motion if int(r['id']) == key]
        yield dict(id=key, points=analyze(frames, readings))


def replay(row):
    held = []
    origin = None
    for d in row['detections']:
        if d['gate']['verified']:
            origin = d['gate']['read']
            break
        if len(held) < 5:
            if d['face'] and d['ball']:
                held.append(d['ball'][2])
            else:
                held.clear()
    if len(held) != 5 or origin is None:
        return [None, None]
    radius = median(held)
    frames = []
    for d in row['detections']:
        f, b, gate = d['face'], d['ball'], d['gate']
        frames.append(eye.Mark(1000*(gate['stamp']-origin), 1000*(gate['read']-origin),
            (f[1]-b[1])/radius if f and b else None, (b[0]-f[0])/radius if f and b else None))
    q = [(1000*(t['obs']['now']-origin), t['encoder']) for t in row['trace'] if t['obs']['now'] >= origin-1e-8]
    readings = [(t, float((np.array(x)-q[0][1]) @ LEVER)) for t, x in q]
    return analyze(frames, readings)


def collect(pins):
    result = {'desk': list(recording(pins))}
    for name in ('base', 'learned', 'locked', 'uniform'):
        output = result[name] = []
        for g in range(4):
            path = (ROOT.parent/'cl1519_preload_play'/f'{name}-{g}.json.gz' if name in ('base', 'learned')
                    else ROOT.parent/'cl1514_setup_lesson'/f'active-{g}-{name}.json.gz')
            data = path.read_bytes()
            pins[str(path)] = sha256(data).hexdigest()
            for r in json.loads(gzip.decompress(data)):
                if r['level'] is None:
                    continue
                points = replay(r)
                output.append(dict(id=r['seed'], group=g, points=points,
                                   level=r['level'], contacts=len(r['contacts'])))
        assert len(output) == (24 if name in ('base', 'learned') else 8)
    return result


def errors(row, j, mode, clock='both'):
    p = row['points'][j]
    if not p or not p['scores']:
        return None
    if clock == 'both':
        return np.min([p['scores'][c][mode] for c in CLOCKS], axis=0)
    return np.asarray(p['scores'][clock][mode])


def calibrate(rows, j, mode, omit=None):
    samples = []
    for row in rows:
        values = errors(row, j, mode)
        if row['group'] != omit and row['contacts'] > j and values is not None:
            samples.append(values[LEVELS.index(row['level'])])
    return float(np.quantile(samples, .90, method='higher'))


def validate(rows, base, j, mode):
    total = actual = unique = false_low = 0
    groups = {}
    for row in rows:
        v = errors(row, j, mode)
        if v is None:
            continue
        if row['contacts'] <= j:
            false_low += 1
            continue
        total += 1
        split = len(rows) == 24
        tolerance = calibrate(base, j, mode, row['group'] if split else None)
        ok = bool(v[LEVELS.index(row['level'])] <= tolerance)
        other = .84 if row['level'] < .75 else .62
        reject = bool(v[LEVELS.index(other)] > tolerance)
        actual += int(ok)
        unique += int(ok and reject)
        a = groups.setdefault(str(row['level']), [0, 0, 0])
        a[0] += 1
        a[1] += int(ok)
        a[2] += int(ok and reject)
    return dict(n=len(rows), scored=total, retained=actual, exclusive=unique,
                false_low=false_low, level=groups)


def desk(rows, j, mode, clock, threshold):
    included = {}
    for row in rows:
        v = errors(row, j, mode, clock)
        if v is not None:
            included[row['id']] = [e for e, loss in zip(LEVELS, v) if loss <= threshold]
    sets = list(included.values())
    return dict(n=len(sets), by_activation=included, none=sum(not s for s in sets),
                both=sum(.62 in s and .84 in s for s in sets),
                support=[sum(e in s for s in sets) for e in LEVELS])


def summarize(groups):
    stats = {}
    base = groups['base']
    for j, name in enumerate(('first', 'second')):
        table = stats[name] = {}
        for mode in ('rigid', 'stress'):
            tol = calibrate(base, j, mode)
            checks = {k: validate(rows, base, j, mode) for k, rows in groups.items() if k != 'desk'}
            maps = {clock: desk(groups['desk'], j, mode, clock, tol) for clock in (*CLOCKS, 'both')}
            maps['extra'] = desk(groups['desk'], j, mode, 'both', tol+5)
            table[mode] = dict(tolerance=tol, simulations=checks, desk=maps)
    return stats


def main():
    files = [Path(__file__), Path(eye.__file__), ROOT/'PROTOCOL.md']
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    samples = collect(pins)
    stats = summarize(samples)
    for phase, values in stats.items():
        for mode, s in values.items():
            print(phase, mode, s['tolerance'], s['simulations'])
            for clock, v in s['desk'].items():
                print(clock, v['support'], v['none'], v['both'])
    cpu = sum(p.ru_utime+p.ru_stime for p in map(resource.getrusage,
              (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(samples=samples, levels=LEVELS, stats=stats, cpu=cpu, pins=pins), f, allow_nan=False)
        f.write('\n')
    print(cpu)


if __name__ == '__main__':
    main()
