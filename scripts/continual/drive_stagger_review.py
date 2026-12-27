"""CL1900. Verify public retrieval and score both count resolutions."""
from pathlib import Path
import json

import numpy as np

from . import drive_stagger_transfer as trial
from .drive_stagger_transfer import lab, read, pins, digest, cpu, policy, memory, teacher
from .rally_reuse_score import motion

RESULT = policy.ROOT/'transfer.json'


def review(data, old, demo):
    changed = []
    key, delta = trial.sample(demo)
    assert data['heights'] == teacher.HEIGHTS and len(data['rows']) == 180
    for row, archive in zip(data['rows'], old['rows'], strict=True):
        assert (row['i'], row['j'], row['base']) == (archive['i'], archive['j'], archive['wins'][0][0])
        d, batch = memory.retrieve(key, delta, archive['early'], np.asarray(archive['tapes'][0]),
                                   np.asarray(old['limits']))
        assert row['dist'] == d and ('wins' in row) == (batch is not None)
        if batch is None:
            continue
        assert row['base'] == row['wins'][10][0]
        np.testing.assert_array_equal(batch, row['tapes'][0])
        assert len(row['wins']) == 42 and all(len(a) == (4 if k in (10, 31) else 2)
                                              for k, a in enumerate(row['wins']))
        for x in row['measured']:
            assert len(x) == 4 and all(a[:11] == x[0][:11] for a in x)
        changed.append(row)
    assert len(changed)*88 == data['checks']
    return changed


def stat(changed, resolution, role):
    points = []
    for row in changed:
        limit = min(46, *[len(q) for b in row['measured'] for q in b])
        tape = row['tapes'][resolution][role]
        q = row['measured'][resolution][role]
        points.append(dict(actions=tape[:limit-1], obs=[[None, None, v] for v in q[:limit]]))
    return motion([dict(points=points)])


def summarize(data, old, demo):
    changed = review(data, old, demo)
    stats = [[stat(changed, k, a) for a in range(4)] for k in range(2)]
    rows = []
    for r in changed:
        a = np.array([v[:2] for v in r['wins']]).reshape(2, 21, 2)
        rows.append(dict(i=r['i'], j=r['j'], shared=r['shared'], counts=a.sum(1).tolist(),
                         nominal=[r['wins'][10], r['wins'][31]],
                         strict=bool(a[:, :, 1].all() and not a[:, :, 0].any())))
    total = sum(r['base'] for r in data['rows'])
    wins = np.array([r['nominal'][0] for r in rows], dtype=int)
    source, = [r for r in changed if r['dist'] == 0.]
    approach = [np.round(source['approach'][j][1][:7], 5).tolist() for j in (0, 10, 20)]
    exit_speed = [source['departures'][j][1][2:5] for j in (0, 10, 20)]
    return dict(rows=rows, stats=stats, totals=(total-wins[:, 0].sum()+wins.sum(0)).tolist(),
                source_approach=approach, source_exit=exit_speed)


def main():
    data = read(trial.OUT)
    assert all(digest(p) == h for p, h in data['pins'].items())
    report = summarize(data, read(lab.native.OUT), read(teacher.OUT))
    report.update(pins=pins({Path(__file__), trial.OUT, Path('scripts/continual/rally_reuse_score.py')}),
                  cpu=data['cpu'], scoring_cpu=cpu())
    with RESULT.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print({k: v for k, v in report.items() if k not in ('stats', 'pins')})
    for b in report['stats']:
        for k in ('issued', 'measured'):
            print(k, [[d[k][s] for s in ('rms', 'rapid_rate', 'jerk')] for d in b])


if __name__ == '__main__':
    main()
