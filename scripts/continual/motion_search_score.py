"""CL936. Measure distinct launches recovered, independent of hit multiplicity."""
from pathlib import Path
from time import process_time

import numpy as np

from . import motion_search as job
from .motion_search import ROLES, ROOT, digest, load, worker


def read(files):
    rows, cpu = [], 0.
    for i in range(4):
        data = load(ROOT/f'case-{i}.json.gz', files)
        rows.extend(data['rows'])
        cpu += data['cpu']
    assert len(rows) == len({r['id'] for r in rows}) == 19
    for r in rows:
        for role, d in r['scores'].items():
            legal = np.array(d['legal'])
            assert len(legal) == 96 and not (legal & ~np.array(d['hit'])).any()
            robust = legal.copy()
            if legal.any():
                assert np.shape(d['tests']) == (2, int(legal.sum()))
                robust[legal] &= np.all(d['tests'], axis=0)
            np.testing.assert_array_equal(robust, d['stable'])
            if role in ROLES[:2]:
                for k in ('hit', 'legal', 'costs', 'stable'):
                    assert d[k][:16] == r['scores'][role+'_random'][k][:16]
    return sorted(rows, key=lambda r: r['game']), cpu


def grade(rows):
    groups = dict(all=rows, low=[r for r in rows if r['f'][1] < 1.1],
                  high=[r for r in rows if r['f'][1] >= 1.1])
    summary = {}
    for group, items in groups.items():
        scores = {}
        for k in ROLES:
            d = [r['scores'][k] for r in items]
            scores[k] = {field: sum(any(x[field]) for x in d) for field in ('hit', 'legal', 'stable')}
            scores[k].update(base=sum(x['legal'][0] for x in d), stable_base=sum(x['stable'][0] for x in d),
                trials=sum(sum(x['stable']) for x in d),
                selected=sum(x['stable'][np.argmin(x['costs'])] for x in d))
        summary[group] = dict(n=len(items), **scores)
    stable = {k: {r['game'] for r in rows if any(r['scores'][k]['stable'])} for k in ROLES}
    def compare(a, b):
        return dict(added=sorted(stable[a]-stable[b]), lost=sorted(stable[b]-stable[a]),
                    both=sorted(stable[a]&stable[b]))
    feedback = {k: len(stable[k]) >= max(5, len(stable[k+'_random'])+3) for k in ROLES[:2]}
    return dict(summary=summary, overlap={k: compare(k, k+'_random') for k in ROLES[:2]},
                prefix=compare('pace', 'wait'), feedback=feedback, timing=len(stable['pace']) >= len(stable['wait'])+3)


def main():
    start = process_time()
    files = {Path(__file__), Path(job.__file__)}
    rows, cpu = read(files)
    result = grade(rows)
    print(result)
    worker._write(ROOT/'results.json', dict(**result, cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()
