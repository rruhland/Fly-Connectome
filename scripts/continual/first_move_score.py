"""CL928. Matched gains from early movement and from changing the endpoint."""
from pathlib import Path
from time import process_time

import numpy as np
from . import first_move_trials as job
from .first_move_trials import ROOT, ROLES, worker, digest, load


def summarize(rows):
    if not rows:
        return dict(n=0)
    wins = np.array([r['wins'] for r in rows])
    hits = np.array([r['contacts'][0] for r in rows])
    variation = np.array([r['variation'] for r in rows])
    assert not np.any(wins[:, 0] & ~hits)
    base, stable = wins[:, 0], wins.all(1)
    def score(i):
        y = base[:, i]
        s = stable[:, i]
        return dict(legal=int(y.sum()), hit=int(hits[:, i].sum()), stable=int(s.sum()),
                    saved=int((y & ~base[:, 0]).sum()), lost=int((~y & base[:, 0]).sum()),
                    stable_saved=int((s & ~base[:, 0]).sum()), stable_lost=int((~s & stable[:, 0]).sum()),
                    variation=float(variation[:, i].mean()),
                    travel=float(np.mean([np.linalg.norm(r['displacements'][i]) for r in rows])))
    return dict(n=len(rows), **{k: score(i) for i, k in enumerate(ROLES)})


def grade(rows):
    valid = [r for r in rows if r['match']]
    groups = dict(all=valid, active=[r for r in valid if r['active']],
        ordinary=[r for r in valid if not r['active']], strong=[r for r in valid if r['strong']],
        weak=[r for r in valid if not r['strong']], opened=[r for r in valid if r['opened']],
        first=[r for r in valid if r['leg'] == 1])
    summary = {k: summarize(v) for k, v in groups.items()}
    all_scores = summary['all']
    a, b = all_scores['carry'], all_scores['original']
    passed = (a['saved'] >= 3 and a['stable_saved'] >= 2 and a['lost'] <= 2
              and a['legal'] > b['legal'] and a['stable'] > b['stable']
              and a['variation'] <= 1.15*b['variation'])
    update = all(a['legal'] > all_scores[k]['legal'] and a['stable'] >= all_scores[k]['stable']
                 for k in ('fixed', 'cold'))
    return dict(summary=summary, mismatch=[[r['id'], r['leg']] for r in rows if not r['match']],
                direct=passed, update=update, teacher=all_scores['teacher']['stable_saved'] >= 3)


def read(files):
    cost = 0.
    rows = []
    for i in range(4):
        data = load(ROOT/f'case-{i}.json.gz', files)
        cost += data['cpu'] + load(ROOT/f'cuts-{i}.json', files)['cpu']
        rows.extend(data['rows'])
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 113
    assert sum(r['expected'][0] for r in rows) == 89
    return rows, cost


def main():
    start = process_time()
    files = {Path(__file__), Path(job.__file__)}
    rows, cost = read(files)
    result = grade(rows)
    for k, v in result['summary'].items():
        print(k, v['n'], [(s['legal'], s['saved'], s['lost'], s['stable']) for s in list(v.values())[1:]])
    print('mismatch', result['mismatch'])
    worker._write(ROOT/'results.json', dict(**result, cpu=cost+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
