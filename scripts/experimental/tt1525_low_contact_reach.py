"""Estimate static contact reach on the archived TT1473 fast wings."""

from functools import lru_cache
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import minimize

from . import tt498_public_horizon as public
from .tt1375_rim_audit import frame, incoming, rotary
from .tt4_arena import BALL_RADIUS, PADDLE_RADIUS
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1525_low_contact_reach')
SOURCE = Path('artifacts/tt1473_unified_wings/protocol.json')
STRIDE = .8 * np.asarray(public.STRIDE)[:5]
LIMITS = np.array(public.bound_example())[:, :5]
FACE = np.radians([[24., -11.], [43., 11.]])
FRONT = BALL_RADIUS + .006
MODES = ('static_disk', 'static_inner', 'onset_inner', 'plus6_inner', 'plus9_inner', 'static_30mm')


def pose(arm, parameters):
    """Choose bend and roll to match the face elevation and yaw exactly."""
    pan, shoulder, elbow, pitch, yaw = np.asarray(parameters).T
    relative = pan - yaw
    bend = np.arctan2(np.cos(relative)*np.cos(pitch), np.sin(pitch)) - np.pi - shoulder - elbow
    offset = np.arctan2(*arm.coef[-2:, 1][::-1])
    roll = np.arccos(np.clip(np.sin(relative)*np.cos(pitch), -1., 1.)) - offset
    return np.stack([pan, shoulder, elbow, bend, roll], axis=-1)


def distances(arm, parameters, ball, radius):
    q = pose(arm, parameters)
    center, normal = frame(arm, np.atleast_2d(q))
    delta = ball - center
    axial = (delta*normal).sum(axis=-1)
    radial = np.linalg.norm(np.cross(delta, normal), axis=-1)
    if radius is None:
        gap = np.hypot(np.maximum(radial-PADDLE_RADIUS, 0.), np.maximum(abs(axial)-.006, 0.))
    else:
        gap = np.hypot(np.maximum(radial-radius, 0.), axial-FRONT)
    return gap, q


def solve(arm, ball, limits, seed, radius):
    """Find a feasible low-contact pose and closest sampled distance in metres."""
    bounds = np.column_stack([limits[:, :3], FACE])

    def objective(p):
        gap, _ = distances(arm, p, ball, radius)
        return (gap[0]*100.)**2

    def wrist(p):
        q = pose(arm, p)[3:]
        return np.r_[q-limits[0, 3:], limits[1, 3:]-q]

    p0 = np.r_[seed[:3], np.radians(34.), 0.]
    p1 = np.r_[np.arctan2(-ball[0], arm.coef[1, 0]-ball[1]), limits[0, 1:3], np.radians(35.), 0.]
    best = None
    for start in (p0, p1):
        x = minimize(objective, np.clip(start, *bounds), method='SLSQP', bounds=bounds.T,
                     constraints=[dict(type='ineq', fun=wrist)], options=dict(maxiter=55, ftol=1.e-8))
        if np.min(wrist(x.x)) < -1.e-5:
            continue
        gap, q = distances(arm, x.x, ball, radius)
        if best is None or gap[0] < best[0]:
            best = (float(gap[0]), q.tolist())
        if gap[0] < (.004 if radius else BALL_RADIUS-.004):
            break
    return best


def reference_box(ref, remaining):
    travel = STRIDE * max(0., remaining)
    return np.array([np.maximum(LIMITS[0], np.asarray(ref[:5])-travel),
                     np.minimum(LIMITS[1], np.asarray(ref[:5])+travel)])


def design_point(arm, record, point):
    w = point['windows'][record['k']]
    c = point['placements']['delivered'][record['k']]['near_contact']
    if c:
        ball = incoming(c, c['time'] - 1/480)
        step = c['step'] - 1 - w['t']
        phase = c['time']*60 - .125 - w['t']
        q = np.array(w['ticks'][step]['q'])
        observed = None
        if step+1 < len(w['ticks']):
            q += (phase-step) * (np.asarray(w['ticks'][step+1]['q']) - q)
            center, normal = frame(arm, q)
            offset = np.linalg.norm(np.cross(ball-center[0], normal[0]))
            pitch = np.degrees(np.arcsin(normal[0, 2]))
            yaw = np.degrees(np.arctan2(normal[0, 0], normal[0, 1]))
            observed = dict(radius_mm=1000*offset, pitch=float(pitch), yaw=float(yaw),
                            center_error_mm=1000*np.linalg.norm(center[0]-c['racket']))
        locations = [(phase, ball)]
    else:
        observed = None
        picks = [(i, np.asarray(t['x'])) for i,t in enumerate(w['ticks'])
                 if t['x'] is not None and t['x'][4] < -1 and -1.72 <= t['x'][1] <= -1.37]
        i, _ = min(picks, key=lambda pair:abs(pair[1][1]+1.53))
        q = w['ticks'][i]['q']
        locations = [(i, x[:3]) for i,x in picks]
    options = []
    for phase, ball in locations:
        boxes = [LIMITS, *(reference_box(w['ticks'][t]['ref'], phase-t) for t in (0, 6, 9))]
        modes = [(LIMITS, None), *((box, .060) for box in boxes), (LIMITS, .030)]
        gaps = [solve(arm, ball, box, q, radius) for box, radius in modes]
        options.append(dict(phase=phase, ball=ball.tolist(),
                            gap_mm=[None if g is None else 1000*g[0] for g in gaps],
                            pose=[None if g is None else g[1] for g in gaps]))
    return dict(prefix=record['prefix'], group=record['group'], family=record['family'],
                launch=record['launch'], paid=record['paid'], touch=bool(c), observed=observed, candidates=options)


def summary(rows):
    counts = []
    for mode, cut in enumerate((20., *[5.]*(len(MODES)-1))):
        best = [min((d['gap_mm'][mode] for d in r['candidates'] if d['gap_mm'][mode] is not None), default=None)
                for r in rows]
        counts.append(dict(within=sum(d is not None and d <= cut for d in best),
                           unresolved=sum(d is None for d in best),
                           beyond_plus_10mm=sum(d is not None and d > cut+10 for d in best),
                           median_mm=float(np.median([d for d in best if d is not None]))))
    return dict(n=len(rows), counts=counts)


def run():
    start = process_time()
    read = lru_cache(maxsize=32)(_read)
    source = read(SOURCE)
    arm = rotary.Arm()
    paths = {Path(__file__), SOURCE, rotary.MODEL, Path(rotary.__file__), Path(public.__file__)}
    data = []
    for record in source['rows']:
        path = Path(record['f'])
        paths.add(path)
        assert _hash(path) == source['pins'][str(path)]
        data.append(design_point(arm, record, read(path)['points'][record['j']]))
    groups = dict(wins=[r for r in data if r['paid']], touched_faults=[r for r in data if not r['paid'] and r['touch']],
                  misses=[r for r in data if not r['touch']])
    results = {key:summary(rows) for key,rows in groups.items()}
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json', dict(pins={str(p):_hash(p) for p in sorted(paths)}, limits=LIMITS.tolist(),
                                   face_degrees=np.degrees(FACE).tolist(), stride=STRIDE.tolist(), modes=MODES,
                                   rows=data, results=results, cpu=process_time()-start))
    print(results)


if __name__ == '__main__':
    run()
