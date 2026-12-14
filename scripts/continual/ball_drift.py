"""Training diagnostic of ball velocity in the translating and rotating racket frame."""
from pathlib import Path
import json
import numpy as np

from . import coordinated as c, early_warning
from .early_recovery import digest

ROOT = Path('artifacts/cl013_ball_drift')


def geometry(a, m):
    n = a[..., 7:10] * np.sign(a[..., 8:9])
    gap = m[..., :3] - a[..., 4:7]
    height = (gap*n).sum(-1)
    radius = np.linalg.norm(gap-height[..., None]*n, axis=-1)
    v = m[..., 3:6] - m[..., 12:15] - np.cross(m[..., 9:12], gap)
    closure = -(v*n).sum(-1)
    drift = np.linalg.norm(v + closure[..., None]*n, axis=-1)
    face = (a[..., 18] > 0) & (height > 0) & (radius <= .076)
    return np.stack([radius, closure, n[..., 2], drift], axis=-1), face


def load():
    probe, moves = c.combine('probes'), c.combine('coordinated')
    rows, nominal, stable, _ = c.source.load()
    np.testing.assert_array_equal(probe['legal'], nominal[:, c.PROBES])
    def join(k):
        return np.concatenate([probe[k], moves[k][:, 1:]], axis=1)
    a, m = join('approach'), join('motion')
    x, face = geometry(a, m)
    eligible = join('legal') & face
    y = np.column_stack([stable[:, c.PROBES], c.paired(moves)[:, 1:]])
    example = early_warning.load()[1][-61:]
    cases = []
    for i, row in enumerate(rows):
        obs = example[i]
        assert (obs.panel, obs.launch, obs.leg) == (row['panel'], row['launch'], row['leg'])
        valid = np.flatnonzero(eligible[i])
        p = np.column_stack((a[i], m[i]))[valid]
        _, keep, inverse = np.unique(p, axis=0, return_index=True, return_inverse=True)
        ids = valid[keep]
        conflicts = int((y[i, valid] != y[i, ids[inverse]]).sum())
        cases.append(dict(i=i, x=x[i, ids], y=y[i, ids], panel=row['panel'], launch=row['launch'],
                          leg=row['leg'], fast=bool(obs.commit[0][4] <= -4.), conflicts=conflicts))
    return cases


def fit(cases, dims):
    data = [row for row in cases if len(row['y'])]
    x = np.vstack([row['x'][:, :dims] for row in data])
    y = np.concatenate([row['y'] for row in data])
    w = np.concatenate([np.full(len(r['y']), 1/len(r['y'])) for r in data])
    mean = np.average(x, weights=w, axis=0)
    scale = np.sqrt(np.average((x-mean)**2, weights=w, axis=0)).clip(1e-8)
    design = (x-mean)/scale
    level = np.average(y, weights=w)
    beta = np.linalg.solve((design.T*w)@design+np.eye(dims), (design.T*w)@(y-level))
    return dict(mean=mean.tolist(), scale=scale.tolist(), level=float(level), beta=beta.tolist())


def predict(fit, x):
    z = (x[:, :len(fit['beta'])]-fit['mean'])/fit['scale']
    return np.clip(fit['level']+z@fit['beta'], 0., 1.)


def ranking(score, y):
    if y.all() or not y.any():
        return None
    delta = score[y, None]-score[~y]
    return float((np.sign(delta).mean()+1)/2)


def grade(case, models):
    x, y = case['x'], case['y']
    score = {k: predict(model, x) for k, model in models.items()}
    return dict(**{k: v for k, v in case.items() if k not in ('x', 'y')},
                wins=len(y), paired=int(y.sum()), mixed=bool(y.any() and not y.all()),
                lower=ranking(-x[:, 3], y),
                rank={k: ranking(s, y) for k, s in score.items()},
                brier={k: float(np.mean((s-y)**2)) if len(y) else None for k, s in score.items()})


def summarize(rows):
    ok = [r for r in rows if r['wins']]
    mixed = [r for r in ok if r['mixed']]
    def avg(values):
        return float(np.mean(values)) if values else None
    roles = ('base', 'drift')
    return dict(arrivals=len(rows), launches=len(set(r['launch'] for r in rows)),
                eligible=len(ok), eligible_launches=len(set(r['launch'] for r in ok)),
                mixed=len(mixed), mixed_launches=len(set(r['launch'] for r in mixed)),
                contacts=sum(r['wins'] for r in ok), paired=sum(r['paired'] for r in ok),
                conflicts=sum(r['conflicts'] for r in rows), lower=avg([r['lower'] for r in mixed]),
                rank={k: avg([r['rank'][k] for r in mixed]) for k in roles},
                brier={k: avg([r['brier'][k] for r in ok]) for k in roles})


def report():
    cases = load()
    models = {k: fit(cases[:25], d) for k, d in [('base', 3), ('drift', 4)]}
    rows = [grade(r, models) for r in cases]
    groups = {k: summarize([r for r in rows if r['panel'] == k]) for k in c.source.PANELS}
    groups['later'] = summarize(rows[25:])
    groups['fast'] = summarize([r for r in rows[25:] if r['fast']])
    held = groups['later']['brier']
    passed = (models['drift']['beta'][-1] < 0 and held['drift'] <= .95*held['base']
              and all(g['mixed'] >= 2 and g['brier']['drift'] < g['brier']['base']
                      and g['rank']['drift'] > g['rank']['base']
                      for g in (groups['tt2280'], groups['tt2290'])))
    paths = [ROOT/'PROTOCOL.md', Path(__file__), Path(c.__file__), Path(early_warning.__file__),
             c.source.ROOT/'cases.json', c.source.ROOT/'records.npz']
    paths += sorted(c.ROOT.glob('probes-*.npz')) + sorted(c.ROOT.glob('coordinated-*.npz'))
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths}
    return dict(advance=passed, pins=pins, models=models, groups=groups, rows=rows)


if __name__ == '__main__':
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['advance'], result['models']['drift']['beta'])
    for key, data in result['groups'].items():
        print(key, data)
