"""CL949. Predict an observed effect of two different issued command histories."""
from pathlib import Path
from time import process_time
import json
import subprocess

import numpy as np

from . import level_memory_score as level, impact_slope as run
from .level_memory_score import audit, base

ROOT = Path('artifacts/cl949_movement_difference')
LENGTH = 8


def public(trace):
    unit = 360/4096
    q = np.rint(np.array([t['measured'][1:4] for t in trace])/unit)*unit
    return q, np.array([t['issued'][1:4] for t in trace])


def contrast(a, b):
    assert a['seed'] == b['seed'] and a['prefix'] == b['prefix']
    left, right = a['trace'], b['trace']
    first, other = [next((i for i, t in enumerate(tr) if t.get('readout')), None) for tr in (left, right)]
    assert first == other and left[:first] == right[:first]
    if first is None:
        return
    assert left[first]['obs'] == right[first]['obs']
    q, u = [np.subtract(*v) for v in zip(*(public(tr[first:first+LENGTH+1]) for tr in (left, right)), strict=True)]
    assert q.shape == (LENGTH+1, 3) and not np.any(q[0])
    return q, u[:-1]


def estimate(prep, practice, history, paired):
    empty = []
    base.remember(empty, *public(practice))
    models = dict(zero=np.zeros((3, 8)), generic=base.INITIAL, practice=np.asarray(empty[0]))
    for name, records in [('local', []), ('pooled', history), ('recall', history), ('paired', paired)]:
        gram, rhs, _ = level.prepared(prep, records, 'recall' if name == 'paired' else name)
        models[name] = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]
    return models


def errors(models, q, u, lever):
    design = base.features(u)
    actual = np.diff(q, axis=0)
    scores = {}
    for k, w in models.items():
        predicted = np.einsum('tai,ai->ta', design, w)
        diff = actual-predicted
        scores[k] = dict(angle=float(np.mean(abs(diff))), lift=float(np.mean(abs(diff@lever))*30),
                         prediction=predicted.tolist())
    return scores


def grade(rows):
    def mean(subset, field):
        return {k: float(np.mean([r['scores'][k][field] for r in subset])) for k in rows[0]['scores']}
    grouped = {k: {f: mean(v, f) for f in ('angle', 'lift')} for k, v in
               [('first', rows[:1]), ('all', rows), ('changed', [r for r in rows if r['group'] >= 2])]}
    lift = grouped['all']['lift']
    loo = [mean(rows[:i]+rows[i+1:], 'lift') for i in range(len(rows))]
    checks = {k: lift['paired'] <= .90*lift[k] and all(r['paired'] < r[k] for r in loo)
              for k in ('recall', 'practice')}
    return dict(summary=grouped, checks=checks, passed=all(checks.values()))


def main():
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path(level.__file__), Path(base.__file__),
             Path(base.base.__file__), base.base.SCRIPT, base.job.SCRIPT}
    for name in ('action_identity', 'face_response', 'delayed_contacts', 'drive_gain', 'body_level'):
        files.add(run.SCRIPT.with_name(name+'.cjs'))
    lever = json.loads(subprocess.check_output(['node', '-p',
        'JSON.stringify(require("./scripts/continual/face_response.cjs").lever)']))
    history, paired, rows, missed = [], [], [], []
    for g in range(4):
        left, right = (audit.load(run.ROOT/f'{k}-{g}.json.gz', files)['rows'] for k in ('negative', 'positive'))
        for a, b in zip(left, right, strict=True):
            pair = contrast(a, b)
            if pair is None:
                if a['level'] is not None:
                    missed.append(a['seed'])
                continue
            q, u = pair
            calibration = base.base.move(g%2, a['sign'])['trace']
            models = estimate(a['prefix']['prep'], calibration, history, paired)
            rows.append(dict(group=g, seed=a['seed'], previous=len(history), scores=errors(models, q, u, lever),
                             measured=q.tolist(), issued=u.tolist()))
            base.remember(history, *base.public(a))
            base.remember(paired, q, np.vstack([u, u[-1]]))
    result = grade(rows)
    result.update(rows=rows, lever=lever, missed=missed, cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')
    print(result['summary'], result['checks'], missed, result['cpu'])


if __name__ == '__main__':
    main()
