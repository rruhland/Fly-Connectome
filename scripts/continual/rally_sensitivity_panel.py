"""CL1897. How much could selecting an entire earlier trajectory change?"""
from collections import Counter
import json
from pathlib import Path
from time import process_time

import numpy as np

from .rally_reuse_score import judge
from .rally_reuse_screen import digest, pins, read
from . import rally_sensitivity as probe

FIXED = Path('artifacts/cl1790_fresh_effort')
VELOCITY = Path('artifacts/cl1819_rally_advance')
SMOOTH = Path('artifacts/cl1829_reply_effect')
REPORT = probe.ROOT/'panel.json'


def archive(files):
    metadata = (VELOCITY/'records.json.gz', SMOOTH/'games.json.gz')
    files.update(metadata)
    for root in (VELOCITY, SMOOTH):
        report = root/'results.json'
        files.add(report)
        source = json.loads(report.read_text())['pins']
        assert all(digest(k) == v for k, v in source.items())
    fast, gradual = map(read, metadata)
    assert len(fast['rows']) == 72 and len(gradual['rows']) == 24

    def branch(folder, record, entry, roles):
        src = entry['source']
        if src in roles:
            return roles[src]
        path = folder/f'{src}.json.gz'
        assert digest(path) == record['branches'][src]
        files.add(path)
        return read(path)

    for i in range(24):
        roles = {}
        for mode in ('original', 'fixed'):
            path = FIXED/f'{mode}-{i}.json.gz'
            files.add(path)
            data = read(path)
            assert data['i'] == i and data['role'] == mode
            roles[mode] = data['game']
        for entry in fast['rows'][3*i:3*i+3]:
            assert entry['i'] == i
            roles[entry['role']] = branch(VELOCITY, fast, entry, roles)
        entry = gradual['rows'][i]
        assert entry['i'] == i
        roles['smooth'] = branch(SMOOTH, gradual, entry, roles)
        assert set(roles) == {'original', 'fixed', 'carry', 'frozen', 'raw', 'smooth'}
        assert all(g['points'][0]['card'] == roles['fixed']['points'][0]['card'] for g in roles.values())
        yield roles


def describe(roles):
    verdicts = {k: judge(g) for k, g in roles.items()}
    values = {k: g['returns'] for k, g in roles.items()}
    tapes, groups = [], []
    for k, g in roles.items():
        tape = [p['actions'] for p in g['points']]
        if tape in tapes:
            index = tapes.index(tape)
            equivalent = roles[groups[index][0]]
            for a, b in zip(g['points'], equivalent['points'], strict=True):
                for field in ('card', 'shot', 'obs', 'events', 'placements'):
                    assert a[field] == b[field]
            groups[index].append(k)
        else:
            tapes.append(tape)
            groups.append([k])
    return dict(scores=values, best=max(values.values()), groups=groups,
                identical=len(groups) == 1, verdicts=verdicts)


def main():
    if REPORT.exists():
        raise FileExistsError(REPORT)
    assert digest(probe.PLAN) == probe.LOCK
    files = {probe.PLAN, Path(__file__), Path(probe.__file__),
             Path('scripts/continual/rally_reuse_score.py'),
             Path('scripts/continual/rally_reuse_screen.py')}
    rows = [describe(roles) for roles in archive(files)]
    best = [r['best'] for r in rows]
    summary = dict(best=best, median=float(np.median(best)), total=sum(best),
                   identical=[i for i, r in enumerate(rows) if r['identical']],
                   counts=Counter(len(r['groups']) for r in rows),
                   fixed_total=sum(r['scores']['fixed'] for r in rows),
                   fixed_touches=sum(r['verdicts']['fixed']['touch'] for r in rows),
                   identical_touches=sum(r['identical'] and r['verdicts']['fixed']['touch'] for r in rows))
    print(summary)
    with REPORT.open('x') as f:
        json.dump(dict(rows=rows, summary=summary, cpu=process_time(), pins=pins(files)), f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
