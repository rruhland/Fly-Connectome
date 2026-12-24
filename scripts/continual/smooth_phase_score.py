"""CL945. Score control variation and matched pre-contact movement separately."""
from pathlib import Path
from time import process_time
import numpy as np

from . import smooth_phase as job
from .smooth_phase import ROOT, ROLES, worker, load, digest


def read(files):
    data = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    rows = sorted([r for d in data for r in d['rows']], key=lambda r: (r['game'], r['leg'], r['body']))
    assert len(rows) == len({(r['id'], r['leg'], r['body']) for r in rows}) == 732
    old = load(job.practice.ROOT/'results.json', files)['switch']
    assert [r['shift'] for r in rows] == np.array(old['choices']['carry']).ravel().tolist()
    return rows, old, sum(d['cpu'] for d in data)


def grade(rows, old):
    wins = np.array([r['wins'] for r in rows])
    result = {}
    base = wins[:, 0, 0]
    for i, k in enumerate(ROLES):
        y = wins[:, i, 0]
        s = wins[:, i].all(1)
        metrics = {field: float(np.mean([r[field][i] for r in rows]))
                   for field in ('variation', 'peak', 'ratio', 'turns')}
        result[k] = dict(legal=int(y.sum()), stable=int(s.sum()), by_body=y.reshape(-1, 4).sum(0).tolist(),
            saved=(y & ~base).reshape(-1, 4).sum(0).tolist(),
            lost=(~y & base).reshape(-1, 4).sum(0).tolist(), **metrics)
    for new, name in [('original', 'lead0'), ('cubic', 'carry')]:
        for field in ('legal', 'stable', 'by_body', 'saved', 'lost'):
            assert result[new][field] == old['stats'][name][field]
    constant = max((old['stats']['lead'+str(i)] for i in range(4)), key=lambda v: (v['legal'], v['stable']))
    a, b = result['plateau'], result['original']
    checks = dict(returns=a['legal'] > constant['legal'] and a['stable'] > constant['stable'],
        stock=a['lost'][0] <= 1, variation=a['variation'] <= 1.1*b['variation'],
        motion=a['ratio'] <= 1.1*b['ratio'] and a['ratio'] < result['cubic']['ratio'])
    return dict(scores=result, checks=checks, passed=all(checks.values()))


if __name__ == '__main__':
    start = process_time()
    files = {Path(job.__file__), Path(__file__)}
    rows, old, cpu = read(files)
    result = grade(rows, old)
    print(result)
    worker._write(ROOT/'results.json', dict(**result, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))
