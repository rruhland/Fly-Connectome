"""CL1532. Challenge the repeat limit with alternating impacts and longer flights."""
import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from . import arrival_skill_alternative as cycle
from .arrival_skill_alternative import END, DURATION, ROOT, PREFIX


def speeds(n, m, dz, e=.62):
    """From the ascending flight durations and endpoint height difference, SI units."""
    a, b = 9.81*n/60, 9.81*m/60
    launch = np.array([a+30*dz/n, b-30*dz/m])
    descent = np.array([b+30*dz/m, a-30*dz/n])
    return launch, descent, (launch-e*descent)/(1+e)


def balance(n, m, p, speed):
    from scipy.optimize import linprog
    matrix, rhs, limits = cycle.bounds(p, n+m)
    # Allow a signed lift margin, so even an infeasible pair yields a bound.
    limits[-1] = (None, None)
    z = np.cumsum(np.tile(DURATION, n+m)[:, None]*speed, axis=0)
    np.testing.assert_allclose(z[-1], 0., atol=1.e-12)
    launch, incoming, demands = speeds(n, m, 0.)
    dl, di, dd = [v-x for v, x in zip(speeds(n, m, 1.), (launch, incoming, demands))]
    best = None
    for at in range(len(END)):
        idx = [at, at+n*len(END)]
        delivered = speed[idx]
        offset = z[idx[1]]-z[idx[0]]
        # launch + dl*dz >= sqrt(2gh), incoming + di*dz >= 0,
        # delivered >= max(demands+dd*dz, .05) + margin.
        a = np.vstack([matrix, -np.outer(dl, offset), -np.outer(di, offset),
                       np.outer(dd, offset)-delivered, -delivered])
        b = np.r_[rhs, launch-np.sqrt(2*9.81*.045), incoming, -demands, -.05, -.05]
        a = np.column_stack([a, np.r_[np.zeros(len(a)-4), np.ones(4)]])
        sol = linprog(np.r_[np.zeros(matrix.shape[1]), -1.], A_ub=a, b_ub=b, bounds=limits, method='highs')
        if sol.status == 2:
            continue
        if not sol.success:
            raise RuntimeError(sol.message)
        u = sol.x[:-1]
        dz = offset@u
        v, vin, need = speeds(n, m, dz)
        assert np.all(a@sol.x <= b+1.e-6)
        np.testing.assert_allclose(sol.x[-1], np.min(delivered@u-np.maximum(.05, need)), atol=1.e-6)
        if best is None or sol.x[-1] > best['margin']:
            best = dict(margin=float(sol.x[-1]), phase=float(END[at]), dz=float(dz), launch=v.tolist(),
                        descent=vin.tolist(), need=need.tolist(), available=(delivered@u).tolist(),
                        pitch=u.reshape(3, -1).tolist())
    return best


def main():
    from . import release_learning, paired_lift_prefix
    files = [ROOT/'FOLLOWUP.md', PREFIX, Path(__file__), Path(cycle.__file__)]
    roster = [row for row in json.loads(PREFIX.read_text())['rows'] if row['offer'] == 0]
    rows = []
    for trial in roster:
        p = np.array(trial['params'])
        capacities = {k: cycle.delivery(p, k, 'filtered') for k in range(10, 25)}
        long, pairs = [], []
        for period in range(13, 19):
            speed = capacities[period]
            long.append(dict(period=period, weak=cycle.required(period, .62),
                             point=cycle.optimize(p, period, speed, 0.),
                             window=cycle.optimize(p, period, speed, .5)))
        for n, m in combinations_with_replacement(range(5, 13), 2):
            pairs.append(dict(n=n, m=m, result=balance(n, m, p, capacities[n+m])))
        rows.append(dict(seed=trial['seed'], long=long, pairs=pairs))
        print(trial['seed'], [round(t['point']['best']/t['weak'], 3) for t in long],
              max((t['result']['margin'], t['n'], t['m']) for t in pairs if t['result']),
              release_learning.cpu(), flush=True)
    with (ROOT/'alternating.json').open('x') as f:
        json.dump(dict(pins=paired_lift_prefix.pins(files), rows=rows, cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
