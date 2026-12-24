"""CL896. Read out the angle from image motion and public encoder displacements."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import empty_translation as job
from .empty_translation import ROOT, audit


def direction(sensors, views):
    def point(frames):
        return np.median(np.asarray(frames)[:, 1:], axis=0) if len(frames) >= 3 else None
    still, a, b = point(views[0]+views[3]), point(views[1]), point(views[2])
    raw = float(still[2]) if still is not None else 0.
    if any(p is None for p in (still, a, b)):
        return dict(raw=raw, direct=0., features=None)
    _, y, z = np.subtract(sensors[2]['position'], sensors[1]['position'])
    u, v = b[:2]-a[:2]
    span = np.hypot(u, v)
    if span < 5 or np.hypot(y, z) < .005:
        return dict(raw=raw, direct=0., features=None)
    roll = np.degrees(np.arctan2(y*v+z*u, y*u-z*v))
    direct = raw-roll
    # Perspective, visible foreshortening, and observed travel relative to radius.
    x, h, _, minor, major = still
    features = [direct, roll, x, h, minor/major, major, span/major,
                (a[3]-b[3])/major, a[2]+b[2]-2*raw]
    return dict(raw=raw, direct=float(direct), features=list(map(float, features)), span=float(span))


def train(rows):
    used = [r for r in rows if r['features'] is not None]
    x = np.array([r['features'] for r in used])
    y = np.array([r['angle'] for r in used])
    mu, scale = x.mean(0), np.maximum(1.e-5, x.std(0))
    z = (x-mu)/scale
    coef = np.linalg.solve(z.T@z+np.eye(x.shape[1]), z.T@(y-y.mean()))/scale
    return dict(n=len(used), center=mu.tolist(), weight=coef.tolist(), mean=float(y.mean()))


def predict(fit, x):
    if x is None:
        return 0.
    return float(fit['mean']+np.subtract(x, fit['center'])@fit['weight'])


def grade(rows):
    n = len(rows)
    count = sum(r['features'] is not None for r in rows)
    def metrics(role):
        err = np.array([abs(r['angle']-r.get(role, 0.)) for r in rows])
        return dict(mae=float(err.mean()), within=int(sum(err <= 1)), above=int(sum(err > 2)),
                    worst=float(err.max()), passed=bool(count >= .9*n and err.mean() < 1
                    and sum(err <= 1) >= .75*n and err.max() <= 2))
    return dict(n=n, count=count, **{k:metrics(k) for k in ('zero', 'raw', 'direct', 'learned')})


def report():
    start = process_time()
    files = {Path(__file__), Path(job.__file__)}
    sets = [audit.load(ROOT/f'views-{slot}.json', files) for slot in range(4)]
    rows = []
    for j, (i, panel, mode) in enumerate(job.cases()):
        r = sets[j%4]['rows'][j//4]
        assert (r['panel'], r['mode']) == (panel, mode)
        sensors = job.motion(mode, r['sign'])['sensors']
        assert sensors == r['sensors']
        rows.append(dict(seed=r['seed'], panel=panel, mode=mode, angle=r['angle'],
                         **direction(sensors, r['views'])))
    output = {}
    for mode in job.MODES:
        group = [r for r in rows if r['mode'] == mode]
        model = train([r for r in group if r['panel'] == 'practice'])
        for r in group:
            r['learned'] = predict(model, r['features'])
        costs = [job.cost(job.motion(mode, i)) for i in (-1, 0, 1)]
        results = {k:grade([r for r in group if r['panel'] == k]) for k in ('nominal', 'shifted', 'wide')}
        confident = [k for k in ('direct', 'learned') if all(s[k]['passed'] for s in results.values())]
        print(mode, costs[1], confident)
        for p, s in results.items():
            print(p, s['count'], s['direct'], s['learned'])
        print('Opposing', [(r['angle'], r['raw'], r['direct'], r['learned']) for r in group[-2:]])
        output[mode] = dict(model=model, costs=costs, results=results, passed=confident)
    output.update(rows=rows, cpu=sum(x['cpu'] for x in sets)+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files})
    print(output['cpu'])
    (ROOT/'results.json').write_text(json.dumps(output, allow_nan=False)+'\n')


if __name__ == '__main__':
    report()
