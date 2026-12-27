"""CL1900. Recheck the independent timing and diagnostic teacher records."""
from pathlib import Path
import json

import numpy as np

from . import drive_stagger_teacher as teacher
from .drive_stagger_native import read, digest, policy, pins, cpu

RESULT = policy.ROOT/'results.json'


def verify_grid(trial):
    positions = np.asarray(policy.GRID)
    together = positions[:, 0] == positions[:, 1]
    selected = np.union1d([policy.ZERO], np.flatnonzero(trial['wins']))
    assert np.array_equal(selected, trial['checked']) and len(trial['tests']) == 5
    robust = np.asarray(trial['wins'])
    for probe in trial['tests']:
        robust[selected] &= probe['legal']
    np.testing.assert_array_equal(robust, trial['robust'])
    assert not trial['wins'][policy.ZERO] and all(h or not w for h, w in zip(trial['hit'], trial['wins']))
    return dict(i=trial['i'], j=trial['j'], touch=trial['hit'][policy.ZERO],
                synchronous=int(together@np.asarray(trial['wins'], int)), hit=sum(trial['hit']),
                legal=sum(trial['wins']), robust=int(robust.sum()))


def verify_teacher(row, grid):
    assert grid['i'] == row['i'] and grid['j'] == row['j']
    win, hit, value = [np.ravel([v[k] for v in row['history']]) for k in ('wins', 'hit', 'value')]
    bank = np.vstack([v['x'] for v in row['history']])
    assert bank.shape == (448, 10) and not bank[0].any() and not win[0]
    assert grid['touch'] == hit[0] and not np.any(win & ~hit)
    choices = row['choices']
    np.testing.assert_array_equal(choices, [0, *np.argsort(-value)[win[np.argsort(-value)]][:8]])
    assert np.array_equal(row['tests'][0], win[choices]) and len(row['tests']) == 6
    passed = np.flatnonzero(np.all(row['tests'], axis=0))
    assert row['selected'] == (choices[passed[0]] if len(passed) else None)
    details = dict(hit=int(hit.sum()), legal=int(win.sum()), all_six=len(passed), strict=False)
    if len(passed):
        sweep = np.array(row['sweep'])
        assert sweep.shape == (42, 2)
        np.testing.assert_array_equal(sweep[[10, 0, 20, 31, 21, 41]],
                                      np.array(row['tests'])[:, [0, passed[0]]])
        counts = sweep.reshape(2, 21, 2).sum(axis=1)
        details.update(counts=counts.tolist(), strict=bool(not sweep[:, 0].any() and sweep[:, 1].all()),
                       adjustment=(bank[row['selected']]*teacher.SCALE).tolist())
    return details


def summarize(timing, search):
    assert timing['grid'] == [list(x) for x in policy.GRID] and search['heights'] == teacher.HEIGHTS
    rows = []
    for trial, row in zip(timing['rows'], search['rows'], strict=True):
        summary = verify_grid(trial)
        rows.append(dict(**summary, teacher=verify_teacher(row, summary)))
    assert len(rows) == 9 and sum(r['touch'] for r in rows) == 3
    return rows


def main():
    records = [read(k) for k in (policy.OUT, teacher.OUT)]
    for record in records:
        assert all(digest(k) == h for k, h in record['pins'].items())
    rows = summarize(*records)
    result = dict(rows=rows, checks=[r['checks'] for r in records], cpu=[r['cpu'] for r in records],
                  pins=pins({Path(__file__), policy.OUT, teacher.OUT}), scoring_cpu=cpu())
    with RESULT.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
