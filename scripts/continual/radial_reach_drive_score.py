"""Reconstruct CL1879 drive actions and verify all comparisons on saved evidence."""
import json
from pathlib import Path

import numpy as np

from . import radial_reach_drive as drive
from . import radial_reach_score as score
from .radial_reach_drive import ROLES, OUT, REPORT, HEIGHTS, DENSE, cpu, pins, digest, read


def validate(row):
    n, m = len(row['tapes']), len(row['raw_tapes'])
    changed = n > 1
    assert np.shape(row['wins']) == np.shape(row['hits']) == (9 if changed else 3, n)
    assert not np.any(np.asarray(row['wins']) & ~np.asarray(row['hits']))
    assert row['steps'] == [len(v) for v in row['q']]
    assert len(row['q']) == len(row['exit']) == n
    for q in row['q']:
        assert q[:drive.K+1] == row['q'][0][:drive.K+1]
        assert [z[0] for z in q[:drive.K+1]] == row['pan']
    if not changed:
        assert not row['raw_wins'] and 'dense' not in row
        return 0
    assert np.shape(row['raw_wins']) == (9, m)
    assert row['raw_wins'][0][0] == row['raw_base']
    assert ('dense' in row) == score.durable(row, 'carry') == drive.gains(row)
    checks = 9*(m+n)
    if 'dense' in row:
        assert np.shape(row['dense']) == (41, 4)
        for i, h in enumerate(HEIGHTS):
            expected = [row[p+'wins'][i][row[p+'index'][name]] for p in ('', 'raw_')
                        for name in ('base', 'carry')]
            assert row['dense'][DENSE.index(h)] == expected
        checks += 4*41
    return checks


def verify(data, files):
    source = drive.primary(files)
    assert data['heights'] == list(HEIGHTS) and data['dense'] == list(DENSE)
    assert all(digest(k) == v for k, v in data['pins'].items())
    files.update(map(Path, data['pins']))
    files.update((OUT, Path(__file__), Path(score.__file__),
                  Path('scripts/continual/return_opportunity_score.py'),
                  Path('scripts/continual/rally_reuse_score.py')))
    limits = np.asarray(data['limits'])
    np.testing.assert_array_equal(limits, source['limits'])
    n = len(data['rows'])
    checks = 0
    for i, (row, old) in enumerate(zip(data['rows'], source['rows'][:n], strict=True)):
        meta, batches = drive.proposals(old, limits)
        assert meta == {k: row[k] for k in meta}
        for a, b in (('base', 'base'), ('original', 'carry')):
            for k in ('wins', 'hits'):
                assert [v[row['index'][a]] for v in row[k][:3]] == [
                    v[old['index'][b]] for v in old[k][:3]]
            assert row['q'][row['index'][a]] == old['q'][old['index'][b]]
        checks += validate(row)
        if i == 11:
            assert data['pilot']['checks'] == checks
    assert data['checks'] == checks


def main():
    files = set()
    data = read(OUT)
    verify(data, files)
    rows = data['rows']
    overall = {k: score.performance(rows, k, True) for k in ROLES}
    panels = {p: {k: score.performance([r for r in rows if r['panel'] == p], k) for k in ROLES}
              for p in {r['panel'] for r in rows}}
    dense = {score.record(r): np.sum(r['dense'], axis=0).tolist() for r in rows if 'dense' in r}
    any_durable = {score.record(r): [k for k in ROLES if score.durable(r, k)] for r in rows
                   if any(score.durable(r, k) for k in ROLES)}
    result = dict(n=len(rows), overall=overall, panels=panels, dense=dense, durable=any_durable,
                  carry_vs={k: score.compare(rows, 'carry', k) for k in ROLES},
                  checks=data['checks'], pilot=data['pilot'], native_cpu=data['cpu'], pins=pins(files),
                  cpu=cpu())
    with REPORT.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(result['durable'], dense, cpu())


if __name__ == '__main__':
    main()
