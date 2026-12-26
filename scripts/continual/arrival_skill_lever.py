"""CL1537. Off-center vertical motion with a separate center-driven flex response."""
import json
from pathlib import Path

import numpy as np

from . import arrival_skill_alternative as cycle
from .arrival_skill_alternative import END, TICK, PREFIX

ROOT = Path('artifacts/cl1537_arrival_skill_lever')
OFFSETS = (-.076, -.066, .066, .076)


def lengths(p):
    """Maximum pitch moment arms in the CL1277 geometry, allowing any angles."""
    coef = p[5:31:2]
    vertical = abs(coef[6:11:2])
    vertical[-1] += np.hypot(*coef[11:13])
    link = np.hypot(coef[5:11:2], vertical)
    return np.cumsum(link[::-1])[::-1]


def operators(p, period):
    """Three separate servo responses, before multiplication by a length."""
    gains = p[31:58].reshape(3, 9)
    rigid = -TICK*np.hstack([cycle.response(period, g) for g in gains])
    centered = rigid+sum(cycle.flex(rigid, mode) for mode in p[128:138].reshape(2, 5))
    return centered, rigid


def surface(operators, center, offset):
    base, rigid = operators
    period = base.shape[1]//3
    return np.repeat(center, period)*base+np.repeat(np.broadcast_to(offset, (3,)), period)*rigid


def bound(p, period, model):
    """All signed center levers in a box and arbitrary longitudinal offset up to the rim.

    At a fixed time the constraints and objective separate into three joints. The
    optimum per joint is convex in its lever and offset, maximized at a vertex.
    Reflecting each command around its travel midpoint negates its delivered
    velocity. This pairs opposite vertices even at asymmetric travel limits.
    """
    from scipy.optimize import linprog
    matrix, rhs, ranges = cycle.bounds(p, period)
    responses = np.array([surface(model, lengths(p), r)[:len(END)] for r in (-.076, .076)])
    best = np.zeros((2, len(END), 3))
    for axis in range(3):
        cols = slice(axis*period, (axis+1)*period)
        active = (matrix[:, cols] != 0).any(axis=1)
        a = matrix[active, cols]
        for i, r in enumerate(responses):
            for j, objective in enumerate(r):
                sol = linprog(-objective[cols], A_ub=a, b_ub=rhs[active], bounds=ranges[cols], method='highs')
                if not sol.success:
                    raise RuntimeError(sol.message)
                best[i, j, axis] = -sol.fun
    # Allow independent choices of offset sign for each axis to relax joint geometry.
    return best.max(0).sum(-1)


def check(p, period, model, centers):
    demand = cycle.required(period, .62)
    curves = {}
    for name, center in centers.items():
        data = {}
        for offset in OFFSETS:
            operator = surface(model, center, offset)
            point = cycle.optimize(p, period, operator, 0.)
            result = dict(best=point['best'], phase=point['phase'])
            if point['best'] >= demand and abs(offset) == .066:
                result['window'] = cycle.optimize(p, period, operator, .5)
            data[str(offset)] = result
        curves[name] = data
    relaxed = bound(p, period, model)
    assert max(s['best'] for data in curves.values() for s in data.values()) <= max(relaxed)+1.e-6
    return dict(period=period, demand=demand, relaxed=relaxed.tolist(), curves=curves)


def main():
    from . import release_learning, paired_lift_prefix
    files = [Path(__file__), ROOT/'PROTOCOL.md', PREFIX, Path(cycle.__file__),
             Path(__file__).with_name('fast_impact.cpp')]
    roster = [row for row in json.loads(PREFIX.read_text())['rows'] if row['offer'] == 0]
    output = []
    for row in roster:
        p = np.array(row['params'])
        ready = p.copy()
        ready[111:114] = 0.
        centers = dict(settled=-cycle.levers(p)/TICK, ready=-cycle.levers(ready)/TICK, maximum=lengths(p))
        records = []
        for n in range(6, 19):
            model = operators(p, n)
            np.testing.assert_allclose(surface(model, centers['settled'], 0.),
                                       cycle.delivery(p, n, 'filtered'), atol=1.e-12)
            records.append(check(p, n, model, centers))
        print(row['seed'], {k: [max((round(t['curves'][k][str(offset)]['best']/t['demand'], 3), t['period'])
                                   for t in records) for offset in OFFSETS] for k in centers},
              max(max(t['relaxed'])/t['demand'] for t in records), release_learning.cpu(), flush=True)
        output.append(dict(seed=row['seed'], centers={k: v.tolist() for k, v in centers.items()}, rows=records))
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=output, pins=paired_lift_prefix.pins(files), cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
