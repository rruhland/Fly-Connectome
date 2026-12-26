"""CL1542. Can another periodic motion retain a nearly level face at impact?"""
import gzip
import json
from pathlib import Path

import numpy as np

from . import arrival_posture_delivery as study
from .arrival_posture_delivery import ROOT, POSES, PREFIX, TICK, OFFSET, cycle, lever


def constraints(p, n, arms, taps=None):
    """Vertical speed at the point and total pitch offset on every native sample."""
    if taps is None:
        centered, rigid = lever.operators(p, n)
        kernels = np.diff(p[31:58].reshape(3, 9), axis=1, prepend=0)
    else:
        rigid = study.rates(p, n, taps)
        centered = rigid+sum(cycle.flex(rigid, mode) for mode in p[128:138].reshape(2, 5))
        kernels = taps
    # Interpolate steady angle from its mean and the already computed derivative.
    relative = np.cumsum(rigid*np.tile(cycle.DURATION, n)[:, None], axis=0)
    weight = np.repeat(kernels.sum(1), n)
    # Values at the end of each exchange are samples of the same cyclic discrete filter.
    angle = relative-relative[len(cycle.END)-1::len(cycle.END)].mean(0)-TICK*weight[None]/n
    speed = lever.surface((centered, rigid), arms, OFFSET)
    return speed, angle


def maximum(p, n, models, level):
    from scipy.optimize import linprog
    matrix, rhs, limits = cycle.bounds(p, n)
    times = (np.arange(n)[:, None]+cycle.END).ravel()
    out = []
    for phase in cycle.END:
        at = study.window(times, phase, n)
        speed = np.vstack([s[at] for s, _ in models])
        angle = np.vstack([a[at] for _, a in models])
        bound = np.deg2rad(1. if level else 180.)
        a = np.vstack([matrix, angle, -angle, -speed])
        a = np.column_stack([a, np.r_[np.zeros(len(a)-len(speed)), np.ones(len(speed))]])
        b = np.r_[rhs, np.full(2*len(angle), bound), np.zeros(len(speed))]
        solution = linprog(np.r_[np.zeros(matrix.shape[1]), -1.], A_ub=a, b_ub=b, bounds=limits, method='highs')
        if not solution.success:
            raise RuntimeError(solution.message)
        assert (a@solution.x <= b+1.e-6).all()
        out.append(float(solution.x[-1]))
    return max(out)


def main():
    from . import paired_lift_prefix, release_learning
    files = [Path(__file__), Path(study.__file__), ROOT/'FOLLOWUP.md', PREFIX, POSES, ROOT/'results.json']
    original = json.loads(files[-1].read_bytes())
    poses = json.loads(gzip.decompress(POSES.read_bytes()))
    cases = [r for r in json.loads(PREFIX.read_bytes())['rows'] if r['offer'] == 0]
    responses = [None, *[np.array(v) for v in original['source']['taps'].values()]]
    out = []
    for record, case in zip(original['rows'], cases, strict=True):
        assert record['seed'] == case['seed']
        p = np.array(case['params'])
        n = record['period']
        arms = poses['rows'][record['index']]['lever']
        states = [constraints(p, n, arms, r) for r in responses]
        results = {}
        for label, group in [('nominal', states[:1]), ('desk58', states[-1:]), ('shared', states)]:
            results[label] = [maximum(p, n, group, level) for level in (False, True)]
        np.testing.assert_allclose(results['nominal'][0], record['nominal'], atol=1.e-7)
        row = dict(seed=record['seed'], need=record['need'], speed=results)
        print(row, flush=True)
        out.append(row)
    with (ROOT/'level.json').open('x') as f:
        json.dump(dict(rows=out, pins=paired_lift_prefix.pins(files), cpu=release_learning.cpu()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
