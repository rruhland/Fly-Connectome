"""CL935. Score a single prior-only choice separately from hindsight support."""
from pathlib import Path
from time import process_time
import numpy as np
from . import effect_practice_trials as job
from .effect_practice_trials import ROOT, N, learner, worker, load, digest

ROLES = ('original', 'carry', 'fixed', 'cold', 'scrambled', 'rotated')


def support(rows, start):
    faults = [r for r in rows if not r['legal'][0]]
    wins = [r for r in rows if r['legal'][0]]
    key = slice(start, start+N)
    legal = np.array([r['legal'][key] for r in faults])
    stable = np.array([r['stable'][key] for r in faults])
    hits = np.array([r['hit'][key] for r in faults])
    losses = ~np.array([r['legal'][key] for r in wins])
    return dict(n=len(rows), faults=len(faults), contacts=int(hits.any(1).sum()),
        legal=int(legal.any(1).sum()), stable=int(stable.any(1).sum()),
        launches=len({r['id'] for i, r in enumerate(faults) if stable[i].any()}),
        total_stable=int(stable.sum()), broadest=int(stable.sum(0).max()),
        best_net=int((legal.sum(0)-losses.sum(0)).max()), saved=legal.sum(0).tolist(),
        stable_saved=stable.sum(0).tolist(), lost=losses.sum(0).tolist())


def decide(training, evaluation):
    current, decisions = [], []
    for r in evaluation:
        out = dict(original=0)
        for k in ROLES[1:]:
            h = training if k == 'fixed' else current if k == 'cold' else training+current
            out[k] = learner.choose(h, np.array(r['f']), r['offset'], k)
        decisions.append(out)
        current.append(r)
    return decisions


def grade(rows):
    training = [r for r in rows if r['game'] < 24]
    evaluation = [r for r in rows if r['game'] >= 24]
    options = {k: dict(effect=support(rs, 1), rotated=support(rs, 1+N))
               for k, rs in [('909', training), ('914', evaluation)]}
    decisions = decide(training, evaluation)
    old = np.array([r['legal'][0] for r in evaluation])
    scores = {}
    for k in ROLES:
        selected = [s[k] for s in decisions]
        def read(field):
            return np.array([r[field][i] for r, i in zip(evaluation, selected, strict=True)])
        legal, stable = read('legal'), read('stable')
        scores[k] = dict(legal=int(legal.sum()), stable=int(stable.sum()), changes=sum(i != 0 for i in selected),
            saved=int((legal & ~old).sum()), lost=int((old & ~legal).sum()),
            stable_saved=int((stable & ~old).sum()), variation=float(read('variation').mean()))
    a, b = scores['carry'], scores['original']
    available = all(v['effect']['stable'] >= 4 for v in options.values())
    passed = (available and a['stable_saved'] >= 2 and a['legal'] > b['legal'] and
              a['stable'] > b['stable'] and a['lost'] <= 1)
    transfer = all(a['legal'] > scores[k]['legal'] and a['stable'] >= scores[k]['stable']
                   for k in ('fixed', 'cold'))
    return dict(options=options, scores=scores, decisions=decisions, available=available,
                passed=passed, transfer=transfer)


def read(files):
    rows = []
    cpu = 0.
    for slot in range(4):
        d = load(ROOT/f'case-{slot}.json.gz', files)
        rows.extend(d['rows'])
        cpu += d['cpu']
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 66
    for r in rows:
        mask = np.array(r['legal'])
        assert not (mask & ~np.array(r['hit'])).any()
        expected = mask.copy()
        if mask.any():
            assert len(r['perturb']) == 2
            expected[mask] &= np.array(r['perturb']).all(0)
        np.testing.assert_array_equal(expected, r['stable'])
    return sorted(rows, key=lambda r: (r['game'], r['leg'])), cpu


def main():
    start = process_time()
    files = {Path(__file__), Path(job.__file__), Path(learner.__file__)}
    rows, cpu = read(files)
    result = grade(rows)
    print(result['scores'])
    for k, data in result['options'].items():
        for key, v in data.items():
            print(k, key, {i: x for i, x in v.items() if not isinstance(x, list)})
    worker._write(ROOT/'results.json', dict(**result, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
