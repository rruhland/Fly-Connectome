"""CL1538. Center-driven flex and extra rigid lift under CAD moment arms."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import arrival_posture as setup, arrival_skill_lever as lever
from .arrival_posture import POSES, ROOT, PREFIX, PERIODS, OFFSET
from .arrival_skill_lever import cycle


def box(p, period, operators, span):
    """Separate the three axes only for the exact-phase upper bound."""
    from scipy.optimize import linprog
    matrix, rhs, ranges = cycle.bounds(p, period)
    scores = np.zeros((2, len(cycle.END), 3))
    for i, arms in enumerate(span):
        op = lever.surface(operators, arms, OFFSET)
        for axis in range(3):
            cols = slice(axis*period, (axis+1)*period)
            active = (matrix[:, cols] != 0).any(axis=1)
            for j, objective in enumerate(op[:len(cycle.END)]):
                sol = linprog(-objective[cols], A_ub=matrix[active, cols], b_ub=rhs[active],
                              bounds=ranges[cols], method='highs')
                if not sol.success:
                    raise RuntimeError(sol.message)
                scores[i, j, axis] = -sol.fun
    return scores.max(0).sum(1)


def mask(rows, group):
    visible = np.array([r['side'][group] for r in rows]) >= 0
    good = np.array([r['usable'] for r in rows])
    return (good & visible[:, :3].all(1))[:, None] & visible[:, 3:]


def score(data, group, p):
    rows = data['rows']
    assert np.min(data['wrist'][group]) >= 0
    bright = mask(rows, group)
    arms = np.array([r['lever'] for r in rows])
    results = []
    for k, size in enumerate(PERIODS):
        n = int(size)
        option = data['selection'][group][k]
        index = option['index']
        assert bright[:, k].sum() == option['count'] and bright[index, k]
        available = arms[bright[:, k]]
        span = np.array([available.min(0), available.max(0)])
        matrix = lever.operators(p, n)
        delivery = lever.surface(matrix, arms[index], OFFSET)
        point = cycle.optimize(p, n, delivery, 0.)
        window = cycle.optimize(p, n, delivery, .5)
        upper = box(p, n, matrix, span)
        assert np.all(point['by_phase'] <= upper+1.e-6)
        results.append(dict(period=n, n=option['count'], index=index, span=span.tolist(),
                            upper=float(upper.max()), point=point, window=window,
                            need=cycle.required(n, .62)))
    return results


def main():
    from . import paired_lift_prefix, release_learning
    files = [Path(__file__), Path(setup.__file__), Path(lever.__file__), Path(cycle.__file__), PREFIX, POSES]
    data = json.loads(gzip.decompress(POSES.read_bytes()))
    assert paired_lift_prefix.pins([Path(k) for k in data['pins']]) == data['pins']
    records = [r for r in json.loads(PREFIX.read_bytes())['rows'] if r['offer'] == 0]
    rows = []
    for g, r in enumerate(records):
        out = score(data, g, np.array(r['params']))
        rows.append(dict(seed=r['seed'], results=out))
        print(r['seed'], 'upper', max(t['upper']/t['need'] for t in out),
              'exact/window', [max((t[k]['best']/t['need'], t['period']) for t in out)
                               for k in ('point', 'window')], release_learning.cpu(), flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows, pins=paired_lift_prefix.pins(files), cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
