"""CL1541. Diagnostic finite vertical contact schedules and nonlinear reissues."""
import json
from pathlib import Path

import numpy as np

from . import arrival_skill_alternative as cycle, arrival_skill_alternative_replay as replay
from . import paired_lift_prefix, contact_budget as control

ROOT = Path('artifacts/cl1541_finite_lift')
G = 9.81
POWER = np.sqrt(2*G*.045)
SOURCE = Path(__file__).with_name('fast_impact.cpp')


def bounds(r):
    """Position variables are relative to the activation reference."""
    n = r['stop']-r['start']
    step = np.eye(3*n)-np.eye(3*n, k=-3)
    change = step@step
    high = np.full(3*n, 8.)
    high[-3:] = 4.
    cap = np.repeat(np.where(np.arange(r['start'], r['stop']) < r['k'], 7., 4.), 3)
    origin = np.array(r['params'][111:114])
    lo, hi = np.maximum(-34., -34-origin), np.minimum(34., 34-origin)
    limits = list(zip(np.tile(lo, n), np.tile(hi, n)))+[(None, None)]
    a = np.vstack([step, -step, change, -change])
    return np.column_stack([a, np.zeros(len(a))]), np.r_[high, high, cap, cap], limits


def response(read, r):
    """Affine intercept and central derivative of CL1277 height + vertical flex."""
    p = np.array(r['params'])
    p[106] = 0.
    start, stop = r['start'], r['stop']
    d = 3*(stop-start)
    tape = np.tile(p[110:115], (2*d+1, stop, 1))
    eps = .001
    basis = eps*np.eye(d).reshape(d, -1, 3)
    tape[:d, start:, 1:4] += basis
    tape[d:2*d, start:, 1:4] -= basis
    heights = read(p, tape)[:, :, 0]
    h = np.column_stack([(heights[:d]-heights[d:2*d]).T/(2*eps), heights[-1]+.026])
    dt = np.tile(cycle.DURATION, stop)
    return np.cumsum(dt), h, np.diff(h, axis=0, prepend=h[:1])/dt[:, None]


def sample(data, t):
    times, z, v = data
    i = np.searchsorted(times+1.e-10, t)
    if not 0 < i < len(times):
        raise ValueError(t)
    return z[i] + (t-times[i])*v[i], v[i]


def flights(data, p, schedule):
    """Rows are affine in commands. Last coordinate is the constant."""
    initial = np.eye(1, data[1].shape[1], data[1].shape[1]-1)[0]
    z, v, t = initial*p[117], initial*p[120], 0.
    eq, incoming, lifts, launches = [], [], [], []
    for at in schedule:
        h, face = sample(data, at)
        dt = at-t
        eq.append(z+v*dt-.5*G*dt**2*initial-h)
        descent = G*dt*initial-v
        incoming.append(descent)
        lifts.append(face)
        v = p[109]*descent+(1+p[109])*face
        launches.append(v)
        z, t = h, at
    return [np.array(x) for x in (eq, incoming, lifts, launches)]


def solve(base, data, p, schedule):
    from scipy.optimize import linprog
    a, b, limits = base
    eq, descent, lift, launch = flights(data, p, schedule)
    requirements = np.vstack([descent, lift[1:], launch[1:]])
    extra = np.zeros_like(requirements)
    extra[:, :-1] = -requirements[:, :-1]
    extra[1-len(schedule):, -1] = 1.
    rhs = requirements[:, -1].copy()
    rhs[len(schedule):2*len(schedule)-1] -= .05
    lhs = np.vstack([a, extra])
    rhs = np.r_[b, rhs]
    c = np.zeros(len(limits))
    c[-1] = -1.
    result = linprog(c, A_ub=lhs, b_ub=rhs,
                     A_eq=1000*np.column_stack([eq[:, :-1], np.zeros(len(eq))]),
                     b_eq=-1000*eq[:, -1], bounds=limits, method='highs')
    if result.status == 2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    x = result.x
    assert (lhs@x-rhs).max() < 1.e-6
    q = np.r_[x[:-1], 1.]
    assert abs(eq@q).max() < 1.e-7 and abs(min(launch[1:]@q)-x[-1]) < 1.e-6
    return dict(times=list(schedule), speed=float(x[-1]), height=float(max(0., x[-1])**2/(2*G)),
                launch=(launch@q).tolist(), lift=(lift@q).tolist(), descent=(descent@q).tolist(),
                pitch=x[:-1].reshape(-1, 3).tolist())


def search(r, data):
    p = np.array(r['params'])
    t = (p[120]+np.sqrt(p[120]**2+2*G*(p[117]-p[127]-.026)))/G
    base = bounds(r)
    stages = []
    parents = [[t+delta/30] for delta in (-.06, -.03, -.01, 0., .01, .03, .06)]
    for k in range(2, 5):
        options = []
        tried = 0
        for seq in parents:
            for gap in np.arange(6 if k==2 else 4, 11 if k==2 else 10, .5):
                at = seq[-1]+gap/30
                if at >= r['stop']/30:
                    break
                tried += 1
                solution = solve(base, data, p, seq+[at])
                if solution is not None:
                    options.append(solution)
        options.sort(key=lambda s: -s['speed'])
        parents = [s['times'] for s in options if s['speed'] >= POWER-1.e-8]
        stages.append(dict(tried=tried, feasible=len(options), powered=len(parents), solutions=options))
    return stages


def quantize(r, positions):
    """Track a solution with integer commands and enough room to stop."""
    start, stop = r['start'], r['stop']
    tape = np.array(r['commands'][0], dtype=int)
    origin = np.array(r['params'][111:114], int)
    assert np.array_equal(origin, tape[start-1, 1:4])
    lo, hi = np.maximum(-34, -34-origin), np.minimum(34, 34-origin)
    q = rate = np.zeros(3, int)
    for j, target in enumerate(positions, start):
        cap = 7 if j < r['k'] else 4
        speed = 4 if j == stop-1 else 8
        low = np.maximum.reduce([rate-cap, lo-q, -((q-lo+4)//2), np.full(3, -speed)])
        high = np.minimum.reduce([rate+cap, hi-q, (hi-q+4)//2, np.full(3, speed)])
        assert np.all(low <= high)
        rate = np.clip(np.rint(target).astype(int)-q, low, high)
        q = q+rate
        tape[j, 1:4] = origin+q
    tape[stop:, 1:4] = origin+q
    control.check(r, tape, 'free')
    delta = np.diff(tape[:, 1:4], axis=0, prepend=tape[:1, 1:4])
    assert np.max(abs(np.diff(delta[r['k']-1:], axis=0))) <= 4
    return tape


def score(r, stages, call):
    options = [s for stage in stages for s in stage['solutions']]
    tapes = np.stack([np.array(r['commands'][0])]+[quantize(r, s['pitch']) for s in options])
    params = list(control.archive.conditions(r, np.array(r['original'])))
    h = np.stack([call(p, tapes) for p in params])
    deadline = (r['stop']+params[0][107])/30
    checks = np.array(r['checks'][0])
    np.testing.assert_allclose(h[0, 0, :len(checks)], checks, atol=1.e-8, rtol=0)
    assert np.count_nonzero(h[0, 0, :, 3]) == len(checks)
    counts = control.counts(h, deadline)
    valid = (h[..., 3] > 0) & (h[..., 3] < deadline)
    reports = []
    for i, u in enumerate(tapes):
        reports.append(dict(commands=u[r['start']:r['stop'], 1:4].tolist(),
            powers=counts[:, i].tolist(), touches=valid[:, i].sum(1).tolist(),
            impacts=h[0, i, valid[0, i]].tolist()))
    for s, report in zip(options, reports[1:], strict=True):
        s['replay'] = report
    return reports[0]


def main():
    from . import release_learning, sliding_impact as fork
    files = [ROOT/'PROTOCOL.md', SOURCE, cycle.PREFIX, fork.CONTACT, Path(__file__),
             *(Path(x.__file__) for x in (control, control.archive, fork, cycle, replay,
                                          paired_lift_prefix, release_learning))]
    rows = []
    with replay.recorder(SOURCE) as read, fork.runtime() as call:
        for r in json.loads(cycle.PREFIX.read_bytes())['rows']:
            if r['offer'] != 0:
                continue
            assert r['params'][109] == .62
            stages = search(r, response(read, r))
            archive = score(r, stages, call)
            rows.append(dict(seed=r['seed'], archive=archive, stages=stages))
            print(r['seed'], [(x['tried'], x['feasible'], x['powered'],
                round(x['solutions'][0]['height']*1000, 2) if x['feasible'] else None,
                max((s['replay']['powers'][0] for s in x['solutions']), default=None))
                for x in stages], release_learning.cpu(), flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows, pins=paired_lift_prefix.pins(files), cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
