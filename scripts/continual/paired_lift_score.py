"""CL1513. Summarize the primary screen and diagnose vertical separation."""
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import paired_lift as study
from .paired_lift import ROOT, PREFIX, pins


def summary(rows, key):
    values = [r['options'][key] for r in rows]
    baseline = [r['options']['archive'] for r in rows]
    stats = dict(after=sum(x['after'] for x in values))
    for group, fn in [('nominal', lambda x: x[0]), ('robust', min)]:
        n = np.array([fn(x['runs']) for x in values])
        d = n-np.array([fn(x['runs']) for x in baseline])
        stats[group] = dict(total=int(n.sum()), first=n[[r['offer'] == 0 for r in rows]].tolist(),
            thresholds=[int(sum(n >= i)) for i in (1, 2, 3, 4, 8)], gains=int(sum(d[d > 0])),
            losses=int(-sum(d[d < 0])))
    for signal in ('issued', 'measured'):
        m = [x['motion'][signal] for x in values]
        stats[signal] = {k: sum(a[k] for a in m) for k in ('reversals', 'rapid')}
        for k in ('speed', 'jerk_per_speed'):
            stats[signal][k] = median(a[k] for a in m)
    stats['hold_deg'] = median(x['motion']['hold_deg'] for x in values)
    return stats


def flat(h2, delta, lift, e=.62):
    """Continuous approximation for a horizontal frictionless paddle."""
    approach = np.sqrt(19.62*(h2-delta))
    outgoing = e*approach+(1+e)*lift
    return max(outgoing, 0.)**2/19.62


def frontier(h, deadline):
    a, b = h[:, :, 1], h[:, :, 2]
    eligible = (a[:, :, 0] > .05) & (a[:, :, 1] >= .045) & (b[:, :, 0] > .05) & (b[:, :, 3] < deadline)
    y = np.where(eligible, b[:, :, 1], -1.)
    def mm(x):
        return float(1000*x) if x >= 0 else None
    nominal, robust = mm(y[0].max()), mm(y.min(axis=0).max())
    if nominal is None:
        return dict(nominal=None, robust=robust)
    top = int(np.argmax(y[0]))
    fastest = np.max(b[0, eligible[0], 0])
    tied = (b[0, :, 0] == fastest) & eligible[0]
    return dict(nominal=nominal, robust=robust, fast=mm(y[0, tied].max()),
                lift=mm(b[0, top, 0]), fastest=mm(fastest),
                delta=float(1000*(b[0, top, 4]-a[0, top, 4])), radius=mm(b[0, top, 2]))


def diagnose(sim, r, record):
    assert r['seed'] == record['seed']
    p = np.array(r['params'])
    deadline = (p[107]+r['stop'])/30
    result = {'seed': r['seed']}
    base = np.array(r['commands'][0])
    for key in ('early', 'late'):
        u = study.edit(base, p[110:115], r[key], r['stop'], r['k'])
        _, ids = np.unique(u.reshape(len(u), -1), axis=0, return_index=True)
        h = study.simulate(sim, r)(u[np.sort(ids)])
        n, power, center = study.grade(h, deadline)
        s = record['search'][key]
        assert n[:, 0].tolist() == record['options']['archive']['runs']
        assert (len(ids), int(power.sum()), int(center.sum())) == (s['unique'], s['power'], s['centered'])
        result[key] = frontier(h, deadline)
    original = record['options']['archive']['nominal']
    if len(original) >= 3:
        a, b = original[1:3]
        d = b[4]-a[4]
        result.update(rise=1000*b[1], delta=1000*d, lift=1000*b[0],
                      flat=1000*flat(a[1], d, b[0], p[109]), equal=1000*flat(a[1], 0., b[0], p[109]))
    return result


def main():
    from . import sliding_impact as fork
    src = ROOT/'results.json'
    results = json.loads(src.read_bytes())
    assert pins([Path(p) for p in results['pins']]) == results['pins']
    prefixes = json.loads(PREFIX.read_bytes())['panels']
    report = {}
    with fork.runtime() as sim:
        for panel, rows in results['panels'].items():
            stats = {k: summary(rows, k) for k in rows[0]['options']}
            details = [diagnose(sim, r, record) for r, record in zip(prefixes[panel]['rows'], rows, strict=True)]
            report[panel] = dict(stats=stats, details=details)
            print(panel)
            for k, s in stats.items():
                print(k, s['nominal'], s['robust']['total'])
                print(s['issued'], s['measured'], s['hold_deg'])
            for x in details:
                if 'rise' in x:
                    print(x['seed'], *(round(x[k], 1) for k in ('rise', 'delta', 'flat', 'equal')),
                          x['early'], x['late'])
    files = [src, Path(__file__), ROOT/'FOLLOWUP.md']
    with (ROOT/'summary.json').open('x') as f:
        json.dump(dict(report=report, cpu=study.archive.cpu_time(), pins=pins(files)), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
