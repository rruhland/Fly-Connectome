"""CL1527. Post hoc decomposition of weak third contacts using CL1513's approximation."""
import json
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1527_arrival_skill')


def contributions(contacts):
    """Differences in estimated vertical speed. Split the nonlinear flight term symmetrically."""
    c = np.array(contacts)[:2]
    lift = c[:, 2, 0]
    rise = c[:, 1, 1]
    climb = c[:, 2, 4]-c[:, 1, 4]
    # Evaluate both climbs after both rises. The clipped cross cases are bookkeeping only.
    gravity = .62*np.sqrt(2*9.81*np.maximum(0., rise[:, None]-climb[None, :]))
    change = np.array([1.62*np.diff(lift)[0], np.diff(gravity.mean(1))[0], np.diff(gravity.mean(0))[0]])
    pred = np.diag(gravity)+1.62*lift
    np.testing.assert_allclose(change.sum(), pred[1]-pred[0], atol=1.e-12)
    return dict(lift=lift.tolist(), second_rise=rise.tolist(), climb=climb.tolist(),
                third_rise=c[:, 2, 1].tolist(), predicted_rise=(np.maximum(0., pred)**2/(2*9.81)).tolist(),
                terms=change.tolist())


def main():
    from . import paired_lift_prefix, release_learning
    path = ROOT/'results.json'
    rows = json.loads(path.read_bytes())['screen']['rows']
    data = []
    for r in rows:
        if r['weak'] and all(k[2][3] > 0 for k in r['contacts'][:2]):
            data.append(dict(seed=r['seed'], group=r['group'], **contributions(r['contacts'])))
    diff = np.array([r['terms'] for r in data])
    errors = np.array([np.subtract(r['predicted_rise'], r['third_rise']) for r in data])
    report = dict(n=len(data), mean=diff.mean(0).tolist(), positive=(diff > 0).sum(0).tolist(),
                  max_error=float(abs(errors).max()), mean_error=float(abs(errors).mean()))
    print(report, data[-1])
    with (ROOT/'balance.json').open('x') as f:
        json.dump(dict(rows=data, summary=report, pins=paired_lift_prefix.pins([Path(__file__), path]),
                       cpu=release_learning.cpu()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
