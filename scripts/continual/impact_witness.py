"""CL1549. Different local collision speeds generating identical public arcs."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from . import desk_energy as desk, impact_law as law


def closing(settings, jump, radius):
    """Invert normal impulse per ball mass to recover positive approach speed."""
    material, damping, ratio = settings
    z = jump*(1+ratio*(1+4*(radius/law.RADIUS)**2))
    if not damping:
        return z/(1+material)
    return (z/(-np.expm1(-damping*z))-1/damping)


def arcs(dt, y):
    """Ballistic fit after vertical face and gravity correction. Time in ms."""
    x = np.stack([np.ones_like(dt), dt, np.maximum(0., dt)], axis=-1)
    b, c, jump = np.linalg.lstsq(x, y, rcond=None)[0]
    if not 18 <= b <= 34:
        b = float(np.clip(b, 18., 34.))
        c, jump = np.linalg.lstsq(x[:, 1:], y-b, rcond=None)[0]
    rms = np.sqrt(np.mean((x @ [b, c, jump]-y)**2))
    return b, c, jump, rms


def profile(points, readings, clock):
    stamp, now, gap = np.array([(p.frame, p.read, 20*p.gap) for p in points]).T
    assert len(stamp) == 7 and np.all((np.diff(stamp) > 0) & (np.diff(stamp) <= 85))
    radius = .020*abs(points[3].dx)
    t, z = np.array(readings).T
    frames = stamp if clock == 'stamp' else stamp[3]+33.28*np.arange(-3, 4)
    laws = {l: law.calibration(l, .62, 2., 0.) for l in law.LAWS}
    best = {k: None for k in (*laws, 'constant_and_both', 'all')}
    if radius > law.RADIUS:
        return best
    for delay in (10, 40, 70):
        times = frames-delay
        if np.any(times > now+1e-7) or times[-1] > t[-1]:
            continue
        for offset in range(-24, 25, 2):
            impact = times[3]+offset
            dt = times-impact
            y = gap+np.interp(times, t, z)-np.interp(impact, t, z)+.004905*dt**2
            b, incoming, jump, rms = arcs(dt, y)
            if jump <= 0 or incoming >= 0 or incoming+jump <= 0:
                continue
            face = (np.interp(impact+33, t, z)-np.interp(impact-33, t, z))/66
            required = {l: incoming+closing(s, jump, radius) for l, s in laws.items()}
            ok = {k: abs(v-face) <= .1 for k, v in required.items()}
            record = dict(delay=delay, offset=offset, clearance=b, radius=radius,
                          incoming=incoming, jump=jump, rms=rms, encoder=face, required=required)
            ok.update(constant_and_both=ok['constant'] and ok['both'], all=all(ok.values()))
            for k in best:
                if ok[k] and (best[k] is None or rms < best[k]['rms']):
                    best[k] = record
    return best


def main():
    sample = desk.ROOT/'results.json'
    prior = json.loads(sample.read_bytes())
    tol = prior['stats']['second']['stress']['tolerance']
    pins = law.pins([Path(__file__), Path(law.__file__), Path(desk.__file__),
                     law.ROOT/'DESK.md', sample])

    def read(name):
        source = desk.eye.DESK.replace('optical.csv', name+'.csv')
        data = subprocess.check_output(['git', 'show', source])
        pins[source] = sha256(data).hexdigest()
        assert pins[source] == prior['pins'][source]
        return list(csv.DictReader(data.decode().splitlines()))

    optical, motion = read('optical'), read('readings')
    rows = {}
    for rec in prior['samples']['desk']:
        key = rec['id']
        frames = [desk.eye.Mark(float(r['frame_ms']), float(r['read_ms']),
                       float(r['gap_r']) if r['gap_r'] else None,
                       float(r['dx_r']) if r['dx_r'] else None)
                  for r in optical if int(r['id']) == key]
        i = next(i for i, f in enumerate(frames) if f.frame == rec['points'][1]['low'])
        readings = [(float(r['read_ms']), float(r['lift_mm'])) for r in motion if int(r['id']) == key]
        rows[key] = {c: profile(frames[i-3:i+4], readings, c) for c in desk.CLOCKS}
        rows[key]['projected_radius'] = .020*abs(frames[i].dx)
    summary = {}
    for c in desk.CLOCKS:
        summary[c] = {l: [key for key, item in rows.items() if item[c][l] and item[c][l]['rms'] <= tol]
                      for l in rows[51][c]}
    print(summary)
    cpu = law.prior.archive.cpu_time()
    with (law.ROOT/'witness.json').open('x') as stream:
        json.dump(dict(rows=rows, tolerance=tol, summary=summary, pins=pins, cpu=cpu), stream, allow_nan=False)
        stream.write('\n')
    print(cpu)


if __name__ == '__main__':
    main()
