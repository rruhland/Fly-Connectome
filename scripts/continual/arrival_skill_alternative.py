"""CL1532. Offline periodic lift capacity for an idealized vertical repeat."""
import json
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1532_arrival_skill_alternative')
PREFIX = ROOT.parent/'cl1521_preload_feedback/prefix.json'
PERIODS = range(6, 13)
TICK = 2*np.pi/4096
END = np.sort(np.r_[np.arange(1, 21)/20, .21, .96])
DURATION = np.diff(np.r_[0., END])/30
MODELS = ('filtered', 'rigid', 'ideal')


def required(period, restitution):
    """Equal-height vertical flight, no drag, one collision per command cycle."""
    return 9.81*period/60*(1-restitution)/(1+restitution)


def levers(p):
    """CL1277 center height Jacobian in metres per encoder count at the settled origin."""
    q = p[1:4]+TICK*p[111:114]*p[31:58].reshape(3, 9)[:, -1]
    angles = -q.cumsum()
    coeff = p[5:31:2]
    horizontal = coeff[5:11:2].copy()
    vertical = coeff[6:11:2].copy()
    vertical[-1] += np.sin(p[4])*coeff[11]+np.cos(p[4])*coeff[12]
    return -TICK*np.cumsum((horizontal*np.cos(angles)-vertical*np.sin(angles))[::-1])[::-1]


def response(period, gains):
    """CL1277 piecewise linear measured angle, differentiated on each native substep."""
    d = np.eye(period)-np.roll(np.eye(period), 1, axis=0)
    b = sum(g*np.roll(d, i, axis=0) for i, g in enumerate(np.diff(gains, prepend=0)))
    # q at the read blends .96 of b[j-2] with .04 of b[j-1] (before differencing).
    # The slow segment ends at b[j-1], the short final segment moves towards b[j].
    profile = np.where(END[None, :, None] <= .96, np.roll(b, 1, axis=0)[:, None], b[:, None])
    return 30*profile.reshape(-1, period)


def flex(speed, mode):
    """Solve the damped CL1277 mode for its periodic state. Return the velocity correction."""
    w, d, gain = mode[:3]
    e = np.exp(-d*DURATION)
    c, s = e*np.cos(w*DURATION), e*np.sin(w*DURATION)/w
    a = np.stack([c+d*s, s, -s*(w*w+d*d), c-d*s], axis=-1).reshape(-1, 2, 2)
    b = np.stack([-s, 1-c+d*s], axis=-1)

    def step(state, j):
        k = j % len(a)
        return a[k]@state+b[k, :, None]*speed[j]

    product = np.eye(2)
    state = np.zeros((2, speed.shape[1]))
    for j in range(len(speed)):
        product = a[j % len(a)]@product
        state = step(state, j)
    start = state = np.linalg.solve(np.eye(2)-product, state)
    correction = np.empty_like(speed)
    for j in range(len(speed)):
        nxt = step(state, j)
        correction[j] = gain*(nxt[0]-state[0])/DURATION[j % len(a)]
        state = nxt
    np.testing.assert_allclose(state, start, atol=1.e-12)
    return correction


def delivery(p, period, model):
    lever = levers(p)
    gains = p[31:58].reshape(3, 9)
    if model == 'ideal':
        gains = np.ones_like(gains)
    rigid = np.hstack([k*response(period, g) for k, g in zip(lever, gains)])
    if model != 'filtered':
        return rigid
    return rigid+sum(flex(rigid, mode) for mode in p[128:138].reshape(2, 5))


def bounds(p, period):
    origin = p[111:114]
    floor = np.repeat(np.maximum(-34-origin, -34), period)
    ceil = np.repeat(np.minimum(34-origin, 34), period)
    limits = [*zip(floor, ceil), (0., None)]
    d = np.eye(period)-np.roll(np.eye(period), 1, axis=0)
    step = np.kron(np.eye(3), d)
    change = step@step
    matrix = np.vstack([step, -step, change, -change])
    rhs = np.repeat([8, 8, 4, 4], 3*period)
    return matrix, rhs, limits


def optimize(p, period, speed, window):
    from scipy.optimize import linprog
    matrix, rhs, limits = bounds(p, period)
    times = (np.arange(period)[:, None]+END).ravel()
    results = []
    for at in END:
        distance = np.abs((times-at+period/2) % period-period/2)
        rows = speed[distance <= window+1.e-8]
        a = np.vstack([np.column_stack([matrix, np.zeros(len(matrix))]),
                       np.column_stack([-rows, np.ones(len(rows))])])
        b = np.r_[rhs, np.zeros(len(rows))]
        sol = linprog(np.r_[np.zeros(matrix.shape[1]), -1.], A_ub=a, b_ub=b, bounds=limits,
                      method='highs')
        if not sol.success:
            raise RuntimeError(sol.message)
        assert np.all(a@sol.x <= b+1.e-6)
        results.append((sol.x[-1], at, sol.x[:-1]))
    highest, at, witness = max(results, key=lambda t: t[0])
    return dict(best=float(highest), phase=float(at), by_phase=[float(k) for k, _, _ in results],
                pitch=witness.reshape(3, period).tolist())


def main():
    from . import release_learning, paired_lift_prefix
    files = [ROOT/'PROTOCOL.md', PREFIX, Path(__file__), Path(__file__).with_name('fast_impact.cpp')]
    roster = [row for row in json.loads(PREFIX.read_text())['rows'] if row['offer'] == 0]
    assert len(roster) == 4
    rows = []
    for trial in roster:
        p = np.array(trial['params'])
        for model in MODELS:
            for period in PERIODS:
                speed = delivery(p, period, model)
                records = {key: optimize(p, period, speed, window) for key, window in
                           [('point', 0.), ('window', .5)]}
                rows.append(dict(seed=trial['seed'], period=period, model=model, levers=levers(p).tolist(),
                                 weak=required(period, .62), strong=required(period, .84), **records))
            print(trial['seed'], model, [[round(t[k]['best']/t['weak'], 3) for t in rows[-7:]]
                                         for k in ('point', 'window')], release_learning.cpu(), flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(pins=paired_lift_prefix.pins(files), rows=rows, cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
