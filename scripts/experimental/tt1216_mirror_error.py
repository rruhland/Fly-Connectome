"""Can a side-symmetric prediction learn across-face errors from both wings?"""
from pathlib import Path
from time import process_time
import json
import hashlib

import numpy as np

from . import tt1215_signed_intercept as prior

ROOT = Path('artifacts/tt1216_mirror_error')


def mirrored(keys):
    """Left/right reflection changes the sign of each regressor."""
    k = np.atleast_2d(keys)
    x = k[:, 6]
    return np.column_stack((x/.3, np.sign(x)*np.maximum(abs(x)-.25, 0.)/.1, k[:, 3]))


def fit(train, use_failures):
    subset = [r for r in train if r['error'] is not None and (use_failures or r['paid'])]
    x = mirrored([r['key'] for r in subset])
    y = np.clip([r['error'][1] for r in subset], -160., 160.)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]), x.T@y)


def results(rows):
    y = np.array([r['error'][1] for r in rows])
    return dict(n=len(rows), **{name:round(float(np.abs(y-np.array([r[name] for r in rows])).mean()),2)
                    for name in ('zero', 'wins', 'all', 'mirror_wins', 'frozen', 'new_wins', 'mirror_all')})


def run():
    start = process_time()
    summary = prior.ROOT/'summary.json'
    data = json.loads(summary.read_text())
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (summary, Path(__file__).resolve().relative_to(Path.cwd()))}
    arm = prior.model.Arm()
    past, outputs = [], []
    for cohort in prior.GROUPS:
        for fname, h in data['pins'].items():
            if not fname.startswith(f'artifacts/tt{cohort}_'):
                continue
            path = Path(fname)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h
            done = []
            for pt in prior.read(path)['points']:
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    slow = bool((c.get('eligibility') or {}).get('slow'))
                    t = 10 if slow else 6
                    x = prior.feature(w['ticks'], t)
                    error = prior.intercept(arm, w['ticks'][t:])
                    done.append(dict(key=x, error=error, paid=c['legal'], slow=slow, group=cohort))
                    if error is None or cohort < 1187:
                        continue
                    r, = [r for r in data['rows'] if r['launch']==pt['card']['id'] and r['leg']==k]
                    assert r['group']==cohort and r['error']==error.tolist() and r['key']==x.tolist()
                    train = [v for v in past if v['slow']==slow]
                    p = dict(group=cohort, launch=r['launch'], leg=k, slow=slow, paid=c['legal'],
                             error=r['error'], zero=0., wins=r['wins'][1], all=r['all'][1])
                    if r.get('coach_paid') and not r['paid']:
                        p['coach_delta'] = error[1]-r['coach'][1]
                    for use_failures, name in [(False, 'mirror_wins'), (True, 'mirror_all')]:
                        p[name] = float(mirrored(x)[0]@fit(train, use_failures))
                    for name in ('frozen', 'new_wins'):
                        subset = [v for v in train if v['group']<1187 or (name=='new_wins' and v['paid'])]
                        p[name] = float(mirrored(x)[0]@fit(subset, True))
                    outputs.append(p)
            past.extend(done)
    assert len(outputs)==data['stats']['all']['n']
    stats = {}
    for group in (1187, 1203, None):
        for slow in (False, True, None):
            rows = [r for r in outputs if (group is None or r['group']==group)
                    and (slow is None or r['slow']==slow)]
            stats[f'{group or "both"}-{("slow" if slow else "fast") if slow is not None else "both"}'] = {
                name:results([r for r in rows if r['paid']==paid]) for name,paid in [('miss',False),('win',True)]}
    direction = {}
    for name in ('wins', 'all', 'mirror_wins', 'mirror_all'):
        source = [r for r in outputs if 'coach_delta' in r]
        direction[name] = [int(sum(r[name]*r['coach_delta']>0 for r in source)), len(source)]
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'summary.json').open('w') as f:
        json.dump(dict(pins=pins, stats=stats, aligned=direction, rows=outputs, cpu=process_time()-start),f)
    print(stats, direction, process_time()-start)


if __name__=='__main__':
    run()
