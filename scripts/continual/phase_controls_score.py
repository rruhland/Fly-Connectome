"""CL946. Apply decisions without updating from the matched control trials."""
from pathlib import Path
from time import process_time

import numpy as np

from . import phase_controls as job
from .phase_controls import ROOT, load, digest, worker


def read(files):
    parts = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    rows = sorted([r for d in parts for r in d['rows']], key=lambda r: (r['game'], r['leg'], r['body']))
    inputs = sorted([r for i in range(4) for r in load(job.practice.ROOT/f'case-{i}.json.gz', files)['rows']],
                    key=lambda r: (r['game'], r['leg']))
    assert len(rows) == len(inputs)*4 == 732
    for i, r in enumerate(rows):
        b = inputs[i//4]
        assert (r['id'], r['leg'], r['body']) == (b['id'], b['leg'], i%4)
    return rows, load(job.practice.ROOT/'results.json', files), sum(d['cpu'] for d in parts)


def grade(rows, old):
    ix = np.arange(len(rows))
    y = np.array([r['wins'] for r in rows])
    base = y[:, 0, 0]
    games = np.array([r['game'] for r in rows])
    chosen = {k: np.array(p).ravel() for k, p in old['choices'].items()}
    result = {}
    for k, p in chosen.items():
        won = y[ix, p, 0]
        stable = y[ix, p].all(1)
        advantage = y[ix, chosen['carry'], 0].astype(int)-won
        best = max([0]+[int(advantage[games == i].sum()) for i in range(24)])
        metrics = {field: float(np.mean([r[field][a] for r, a in zip(rows, p, strict=True)]))
                   for field in ('variation', 'peak', 'ratio', 'turns')}
        result[k] = dict(legal=int(won.sum()), stable=int(stable.sum()),
            by_body=won.reshape(-1, 4).sum(0).tolist(), saved=(won & ~base).reshape(-1, 4).sum(0).tolist(),
            lost=(~won & base).reshape(-1, 4).sum(0).tolist(), without_best=int(advantage.sum())-best, **metrics)
    a, b, p = (result[k] for k in ('carry', 'lead0', 'prefix'))
    constant = max((result['lead'+str(i)] for i in range(4)), key=lambda r: (r['legal'], r['stable']))
    return dict(stats=result, transfer=a['legal'] > constant['legal'] and a['stable'] > constant['stable']
        and a['lost'][0] <= 1, motion=a['ratio'] <= 1.1*b['ratio'] and a['variation'] <= 1.1*b['variation'],
        memory=a['legal'] >= p['legal']+2 and a['stable'] >= p['stable'] and p['without_best'] > 0)


if __name__ == '__main__':
    start = process_time()
    files = {Path(__file__), Path(job.__file__)}
    rows, prior, cpu = read(files)
    result = {k: grade(rows, prior[k]) for k in ('separate', 'switch')}
    for key, rec in result.items():
        print(key, rec['transfer'], rec['motion'], rec['memory'])
        for k, r in rec['stats'].items():
            print(k, r['legal'], r['stable'], r['by_body'], round(r['variation'], 3),
                  round(r['ratio'], 1), round(r['turns'], 3))
    worker._write(ROOT/'results.json', dict(**result, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))
