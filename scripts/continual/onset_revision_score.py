"""CL913. Score adaptation within a stroke under both simulated drives."""
from pathlib import Path
from time import process_time
import numpy as np

from . import onset_revision as job
from .onset_revision import worker, ROOT, load, digest


def summarize(rows):
    def totals(role, group):
        indices = [r[role] if role in ('pick', 'weak') else int(role == 'always') for r in group]
        y = np.array([r['wins'][i] for r, i in zip(group, indices, strict=True)])
        f = np.array([r['wins'][0] for r in group])
        def measure(k):
            return float(np.mean([r[k][i] for r, i in zip(group, indices, strict=True)]))
        return dict(n=len(group), legal=int(y[:, 0].sum()), stable=int(y[:, 1].sum()),
                    saved=int((y[:, 0] & ~f[:, 0]).sum()), lost=int((f[:, 0] & ~y[:, 0]).sum()),
                    variation=measure('variation'), peak=measure('peak'))
    groups = dict(all=rows, stock=[r for r in rows if not r['weak']], reduced=[r for r in rows if r['weak']],
                  switches=[r for r in rows if r['game'] in (12, 16, 20) and r['leg'] == 0])
    stats = {k: {role: totals(role, group) for role in ('never', 'always', 'weak', 'pick')}
             for k, group in groups.items()}
    passed = (all(stats['all']['pick'][k] > stats['all'][role][k]
                  for k in ('legal', 'stable') for role in ('never', 'always'))
              and all(stats['stock']['pick'][k] >= stats['stock']['never'][k] for k in ('legal', 'stable')))
    return dict(stats=stats, passed=passed, identified=sum(r['weak'] == r['pick'] for r in rows))


def run():
    start = process_time()
    files = {Path(__file__), Path(job.__file__)}
    d = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    old = load(job.onset.ROOT/'results.json', files)['runs']['count']['stats']
    rows = [r for case in d for r in case['rows']]
    assert len({(r['game'], r['leg'], r['weak']) for r in rows}) == len(rows) == 118
    result = summarize(rows)
    assert result['identified'] == old['stock']['full']['identified']
    for j, k in enumerate(('legal', 'stable')):
        assert result['stats']['all']['never'][k] == old['stock']['full'][k]
        assert sum(r['reduced'][j] for r in rows) == old['reduced']['full'][k]
    print(result['passed'], result['identified'], result['stats']['all'])
    worker._write(ROOT/'results.json', dict(result, cpu=sum(v['cpu'] for v in d)+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run()
