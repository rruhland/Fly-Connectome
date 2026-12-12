"""Can each completed swing teach a signed optical error before the next launch?"""
import gzip
import hashlib
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1065_rotary_transfer as model

ROOT = Path('artifacts/tt1215_signed_intercept')
COACH = Path('artifacts/tt1200_switch_coach')
GROUPS = (957, 969, 994, 1187, 1203)


def read(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def feature(ticks, t):
    """All information available before responding at the selected control."""
    r = ticks[t]
    x = r['x']
    q = np.array(r['q'][:5])
    dt = (-1.4-x[1])/x[4]
    return np.r_[x, x[0]+dt*x[3], q, q-ticks[t-1]['q'][:5], r['ref'][:5]-q]


def intercept(arm, history):
    """Optical estimate on a virtual, unbounded face. No reversal required."""
    # Wait for up to four measurements if the decision fell during a bounce.
    j = next((i for i, r in enumerate(history[:5]) if r['x'] and
              r['x'][4] < -.85 and r['x'][5] > -1.5), None)
    if j is None:
        return None
    p, v = np.reshape(history[j]['x'], (2, 3))
    q = np.array([r['q'] for r in history[j:j+28]])
    pose = arm.pose(q)
    time = np.arange(len(q))[:, None]/60
    diff = p + v*time - [0., 0., 4.905]*time**2 - pose[:, :3]
    normal = pose[:, 3:]
    shaft = model.basis(q, *arm.sign)[:, :, 9]
    across = np.cross(normal, shaft)
    gap = np.sum(diff*normal, axis=1)
    gap = np.sign(gap[0])*gap - .026
    hits = np.flatnonzero((gap[1:] <= 0.) & (gap[:-1] > 0.))
    if not hits.size or gap[0] <= 0.:
        return None
    k = hits[0]
    error = np.stack([np.sum(diff*a, axis=1) for a in (shaft, across)], axis=1)
    alpha = gap[k]/(gap[k]-gap[k+1])
    return 1000*(error[k]*(1.-alpha) + error[k+1]*alpha)


def prediction(x, y, paid, test):
    """Fixed polynomial ridge fit. Compare observing all outcomes or wins alone."""
    std = np.maximum(x.std(axis=0), 1.e-5)
    z = np.clip((np.vstack((x, test))-x.mean(axis=0))/std, -3., 3.)
    gram = (1. + (z@z.T)/x.shape[1])**2
    out = {}
    for name, mask in [('wins', paid), ('all', np.ones(len(y), dtype=bool))]:
        ids, = np.nonzero(mask)
        coef = np.linalg.solve(gram[np.ix_(ids, ids)]+np.eye(len(ids)), np.clip(y[ids], -160., 160.))
        out[name] = gram[len(x):, ids]@coef
    return out


def score(rows):
    if not rows:
        return {}
    target = np.array([r['error'] for r in rows])
    def detail(estimate):
        diff = np.linalg.norm(target-estimate, axis=1)
        return dict(mean_mm=round(float(diff.mean()), 2), below_76=int((diff < 76.).sum()))
    return dict(n=len(rows), zero=detail(0.), **{name:detail(np.array([r[name] for r in rows]))
                for name in ('wins', 'all')})


def run():
    start = process_time()
    arm = model.Arm()
    bank, held = [], []
    pins = {}
    used = set()
    for group in GROUPS:
        tag = 'early' if group == 957 else 'prior'
        for path in sorted(Path('artifacts').glob(f'tt{group}_*/{tag}-*.json.gz')):
            current = []
            launches = set()
            pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            for pt in read(path)['points']:
                launch = pt['card']['id']
                launches.add(launch)
                for k, (window, c) in enumerate(zip(pt['windows'], pt['credit'], strict=True)):
                    slow = bool((c['eligibility'] or {}).get('slow'))
                    t = 10 if slow else 6
                    ticks = window['ticks']
                    x = feature(ticks, t)
                    label = intercept(arm, ticks[t:])
                    current.append(dict(group=group, launch=launch, leg=k, slow=slow, paid=c['legal'],
                                        key=x.tolist(), error=None if label is None else label.tolist()))
            assert not used.intersection(launches)
            used.update(launches)
            if group in (1187, 1203):
                for slow in (False, True):
                    prior = [r for r in bank if r['slow']==slow and r['error'] is not None]
                    tests = [r for r in current if r['slow']==slow]
                    if not tests:
                        continue
                    fits = prediction(np.array([r['key'] for r in prior]), np.array([r['error'] for r in prior]),
                        np.array([r['paid'] for r in prior]), np.array([r['key'] for r in tests]))
                    for i, r in enumerate(tests):
                        r.update({name:values[i].tolist() for name, values in fits.items()}, count=len(prior))
                held.extend(current)
            bank.extend(current)
    for i in range(13):
        f = COACH/f'case-{i:02}.json.gz'
        pins[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
        z = read(f)
        c = z['case']
        r, = [r for r in held if r['launch']==c['id'] and r['leg']==c['leg']]
        assert r['slow'] and r['group']==1187 and r['paid']==c['paid']
        assert np.allclose(feature(z['history'], 14), r['key'])
        t = intercept(arm, z['history'][14:])
        r.update(coach_paid=z['replay']['legal'], coach=None if t is None else t.tolist())
    rows = [r for r in held if r['error'] is not None]
    stats = {}
    for group in (1187, 1203):
        for slow in (False, True):
            data = [r for r in rows if r['group']==group and r['slow']==slow]
            stats[f'{group}-{"slow" if slow else "fast"}'] = {
                name:score([r for r in data if r['paid']==paid]) for name, paid in [('miss',False),('win',True)]}
    for name, paid in [('miss',False),('win',True)]:
        stats[name] = score([r for r in rows if r['paid']==paid])
    stats['all'] = score(rows)
    teachers = [r for r in rows if r.get('coach_paid') and not r['paid'] and r['coach'] is not None]
    def aligned(name):
        return sum(int(np.dot(np.subtract(r['error'], r['coach']), r[name])>0.) for r in teachers)
    stats['teacher'] = dict(repairs=len(teachers), aligned={k:aligned(k) for k in ('wins','all','error')})
    for path in (model.MODEL, Path(__file__).resolve().relative_to(Path.cwd()),
                 Path(model.__file__).resolve().relative_to(Path.cwd())):
        pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'summary.json').open('w') as f:
        json.dump(dict(stats=stats, rows=held, history=len(bank)-len(held), pins=pins, cpu=process_time()-start),f)
    print(stats)
    print('scored', len(rows), 'of', len(held), 'cpu', process_time()-start)


if __name__=='__main__':
    run()
