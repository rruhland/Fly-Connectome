"""CL1087. Offline ceilings under the frozen public pitch readout."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time
import warnings

import numpy as np
import scipy
from scipy.optimize import linprog, OptimizeWarning

ROOT = Path('artifacts/cl1087_first_write_frontier')
FILTERS = Path('artifacts/cl758_table_tool/prior.json')
ENERGY = Path('artifacts/cl1084_short_energy/results.json')
SOURCES = {'mean': 'cl1083_ball_law', 'local': 'cl1082_short_desk'}
STEP = 360/4096
# CL743 tangent at Ready, mm/degree, as used in rebound_power_score.py.
LEVER = np.array([-4.935509953355506, -5.402940663393266, -4.153562072358399])
CHOICES = ('free', 'issued', 'hold')


def kernels(filters):
    taps = np.diff(np.pad(np.array(filters), ((0, 0), (1, 1))), axis=1)
    taps[:, 0] += 1
    return taps


def linearize(prefix, origin, taps, h):
    """Return pending and effects per count, ordered as pitch (deg), speeds (mm/s)."""
    assert h > 0
    weights = np.array(prefix[-1]['readout']['weights'])
    u = np.array([t['issued'][1:4] for t in prefix[:-1]])
    q = np.array([t['encoder'] for t in prefix])
    past = np.diff(u, axis=0)[-8:][::-1]
    assert past.shape == (8, 3) and weights.shape == (3, 8)
    future = np.array([sum((past[j]*weights[:, k+j+1] for j in range(7-k)),
                           start=np.zeros(3)) for k in range(8)])
    pitch = (q[-1]-origin).sum() + np.clip(h-np.arange(8), 0, 1) @ future.sum(axis=1)
    dz = np.r_[0., np.diff(q @ LEVER)[-8:], future @ LEVER]
    at = np.interp(h-.5-np.arange(taps.shape[1]), np.arange(-9, 8), dz, left=0, right=0)
    pending = np.r_[pitch, 30*(taps @ at)]
    lag = h-np.arange(int(np.ceil(h)))
    design = []
    for gain, w in zip(LEVER, weights, strict=True):
        angle = np.clip(lag[:, None]-np.arange(8), 0, 1) @ w
        speeds = []
        for tap in taps:
            v = np.convolve(w, tap)
            speeds.append(30*gain*np.interp(lag-.5, np.arange(-1, len(v)+1), np.r_[0, v, 0]))
        design.append(np.column_stack([angle, *speeds]))
    return pending, STEP*np.stack(design, axis=1).reshape(-1, len(pending)).T


def verify(note, model):
    p, a = model
    scale = np.array([1., .001, .001, .001, .001])
    np.testing.assert_allclose(p*scale, note['pending'], atol=1e-8, rtol=0)
    x = a.T*scale/STEP
    ridge = np.diag([.35**2]+[.016**2*4]*4)
    target = np.r_[note['aim'], np.repeat(note['demand'], 4)]
    delta = x @ np.linalg.solve(x.T @ x+ridge, target-p*scale)
    np.testing.assert_allclose(delta[:3], note['change'], atol=1e-8, rtol=0)


def frontier(models, old, origin, previous, issued, aim, smooth=False, average=False):
    """Maximin linear program, with increments in counts and last variable in mm/s."""
    n = max(a.shape[1] for _, a in models)
    cumulative = np.kron(np.tril(np.ones((n//3, n//3))), np.eye(3))
    mat, rhs = [], []

    def upper(coeff, bound, last=0.):
        coeff = np.atleast_2d(coeff)
        mat.append(np.column_stack((coeff, np.full(len(coeff), last))))
        rhs.append(np.broadcast_to(bound, len(coeff)))

    upper(cumulative, np.tile(34+np.minimum(origin, 0)-old, n//3))
    upper(-cumulative, np.tile(34-np.maximum(origin, 0)+old, n//3))
    if smooth:
        diff = np.eye(n)-np.eye(n, k=-3)
        start = np.r_[previous, np.zeros(n-3)]
        upper(diff, 8+start)
        upper(-diff, 8-start)
    for p, a in models:
        data = np.pad(a, ((0, 0), (0, n-a.shape[1])))
        if aim is not None:
            upper(data[0], aim+1-p[0])
            upper(-data[0], 1-aim+p[0])
        if average:
            upper(-data[1:].mean(axis=0), p[1:].mean(), 1.)
        else:
            upper(-data[1:], p[1:], 1.)
    A, b = np.vstack(mat), np.concatenate(rhs)
    scores = {}
    assert np.abs(issued).max() <= 8
    for name, first in zip(CHOICES, [None, issued, np.zeros(3)], strict=True):
        bounds = [(-8, 8)]*n + [(None, None)]
        if first is not None:
            bounds[:3] = [(v, v) for v in first]
        with warnings.catch_warnings():
            # SciPy passes this native HiGHS option through to the solver.
            warnings.filterwarnings('ignore', message='Unrecognized options.*threads', category=OptimizeWarning)
            result = linprog(np.r_[np.zeros(n), -1.], A, b, bounds=bounds,
                             method='highs', options={'threads': 1})
        if result.status == 2:
            scores[name] = None
            continue
        assert result.success and (A @ result.x-b).max() < 1e-6
        if first is not None:
            np.testing.assert_allclose(result.x[:3], first, atol=1e-7)
            assert scores['free'] >= -result.fun-1e-6
        scores[name] = float(-result.fun)
    return scores


def public(prefix, origin, taps):
    t = prefix[-1]
    note = t['readout']
    h, aim = note['h'], note['aim']
    u = np.array([s['issued'][1:4] for s in prefix[-3:]])/STEP
    old, previous, issued = u[1], u[1]-u[0], u[2]-u[1]
    args = old, origin/STEP, previous, issued
    center = linearize(prefix, origin, taps, h)
    verify(note, center)
    times = [center]+[linearize(prefix, origin, taps, z) for z in (h-1, h+1) if z > 0]
    return dict(i=t['i'], h=h, aim=aim, demand=1000*note['demand'], first=issued.tolist(),
                requested_peak=max(map(abs, note['change']))/STEP,
                primary=frontier([center], *args, aim),
                relaxed=frontier([center], *args, None),
                smooth=frontier([center], *args, aim, smooth=True),
                window=frontier(times, *args, aim), window_size=len(times),
                average=frontier([center], *args, aim, average=True)), args


def evaluator(row, j, origin, taps, args, grade):
    trace = row['trace']
    h = row['contacts'][1]['time']*30-trace[j]['i']
    p, a = linearize(trace[:j+1], origin, taps, h)
    aim = trace[j]['readout']['aim']
    u = [t['issued'][1:4] for t in trace[j-1:j+a.shape[1]//3]]
    continuation = np.diff(u, axis=0).ravel()/STEP
    assert np.max(abs(continuation)) <= 8
    pred = p+a @ continuation
    return dict(h=h, primary=frontier([(p, a)], *args, aim),
                minimum=grade['minimum'], actual=grade['actual'], active=grade['active'],
                recorded_speeds=pred[1:].tolist(), recorded_pitch_error=float(pred[0]-aim))


def summarize(scores, targets):
    summary = {}
    for key in CHOICES:
        vals = [s[key] for s in scores if s[key] is not None]
        summary[key] = dict(feasible=len(vals), median=median(vals) if vals else None,
                            reaches=sum(s[key] is not None and s[key] >= y
                                        for s, y in zip(scores, targets, strict=True)))
    for x, y in [('free', 'issued'), ('free', 'hold'), ('issued', 'hold')]:
        values = [s[x]-s[y] for s in scores if s[x] is not None and s[y] is not None]
        summary[x+'_minus_'+y] = dict(n=len(values), median=median(values) if values else None)
    return summary


def recovers(s, minimum):
    return s['free'] is not None and s['free'] >= minimum and (
        s['issued'] is None or s['issued'] < minimum)


def report(rows):
    active = [r for r in rows if 'public' in r]
    goals = [r['public']['demand'] for r in active]
    minima = [r['evaluation']['minimum'] for r in active]
    clocks = {}
    for name in ('primary', 'relaxed', 'smooth', 'window', 'average'):
        scores = [r['public'][name] for r in active]
        clocks[name] = summarize(scores, goals)
    forecast = [r['public']['primary'] for r in active]
    actual = [r['evaluation']['primary'] for r in active]
    both = [r['seed'] for r, y, a, b in zip(active, minima, forecast, actual, strict=True)
            if recovers(a, y) and recovers(b, y)]
    error = [np.mean(t['recorded_speeds'])-t['actual'] for t in (r['evaluation'] for r in active)]
    return dict(offers=len(rows), openings=len(active), public=clocks,
                evaluation=dict(forecast=summarize(forecast, minima), actual=summarize(actual, minima),
                                recovered_both=both, recorded_mae=float(np.mean(np.abs(error))),
                                recorded_bias=float(np.mean(error))))


def main():
    start = process_time()
    taps = kernels(json.loads(FILTERS.read_text()))
    grades = json.loads(ENERGY.read_text())['groups']
    files = {Path(__file__), ROOT/'PROTOCOL.md', FILTERS, ENERGY, Path('tests/test_first_write_frontier.py')}
    files.update(Path(__file__).with_name(name+'.cjs') for name in
                 ('face_response', 'common_lift', 'face_policy', 'joint_moments', 'execution_memory',
                  'continuous_ready'))
    results = {}
    for role, source in SOURCES.items():
        rows = []
        grade = {g['seed']: g for g in grades[role]}
        for group in range(4):
            path = ROOT.parent/source/f'part-{group}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                data = json.load(f)
            for row in data:
                if row['role'] != role or row['level'] is None:
                    continue
                seed, trace = row['seed'], row['trace']
                item = dict(seed=seed, group=group, level=row['level'])
                rows.append(item)
                j = next((i for i, t in enumerate(trace) if t.get('readout')), None)
                assert (j is not None) == grade[seed]['started']
                if j is None:
                    continue
                origin = np.array(row['prefix']['origin'][1:4])
                item['public'], args = public(trace[:j+1], origin, taps)
                item['evaluation'] = evaluator(row, j, origin, taps, args, grade[seed])
        assert len(rows) == len(grade) == 32
        groups = {str(e): report([r for r in rows if r['level'] == e]) for e in (.45, .53, .61, .69)}
        results[role] = dict(rows=rows, groups=groups)
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    result = dict(results=results, pins=pins, numpy=np.__version__, scipy=scipy.__version__,
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False, sort_keys=True)+'\n')
    print('CPU seconds', result['cpu'])


if __name__ == '__main__':
    main()
