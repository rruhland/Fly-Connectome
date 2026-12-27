"""CL1846. A fixed-clock feedback comparison on opposite sides of the face."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import return_effect_score as review
from .return_effect_score import run, policy, ROOT, pins, cpu, digest, read, scoring

PLAN = ROOT / 'DIRECTION.md'
OUT = ROOT / 'direction.json.gz'
RESULT = ROOT / 'direction.json'
ROLES = ('ordinary', 'down', 'up', 'raw_down', 'raw_up')


def correction(arm, shift, limits, weights, ref, base, sample):
    refs = policy.tracking.references(ref, base, limits)
    measured = policy.tracking.prediction(refs, weights)
    tape, d = policy.movement(arm, shift, base, limits, refs, measured, sample, 'locked')
    if not d['changed'] or np.linalg.norm(d['residual']) > .076:
        return 0, base, base, d
    side = -1 if d['residual'][2] < 0. else 1
    end = int(d['t'])-2
    filtered = policy.filter_rates(tape, sample[0], end)
    assert np.array_equal(filtered[:sample[0]], base[:sample[0]])
    return side, filtered, tape, d


def proposal(record, arm, shift, limits, weights):
    base = np.asarray(record['base'])
    sample = policy.observe(record['track'])
    side, filtered, tape, details = correction(arm, shift, limits, weights, np.array(record['ref']), base, sample)
    index = dict.fromkeys(ROLES, 0)
    batch = [base]
    if side:
        k = 'down' if side < 0 else 'up'
        index[k], index['raw_'+k] = 1, 2
        batch.extend([filtered, tape])
    row = dict(i=record['i'], panel=record['panel'], j=record['j'], side=side,
               details=details, k=sample[0] if sample else None, index=index)
    return row, np.stack(batch)


def native():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay
    assert not OUT.exists()
    primary = read(run.OUT)
    assert len(primary['rows']) == 408
    assert all(digest(k) == h for k, h in primary['pins'].items())
    files = {Path(__file__), PLAN, run.OUT, review.RESULT, Path(review.__file__), *map(Path, primary['pins'])}
    games, first, public = run.public_cases(files)
    physical = run.cases(files, first)
    arm, shift = body.Arm(), job.engine.load_shift()
    weights = run.tracking.practice(games).weights()
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for record, case in zip(public, physical, strict=True):
                row, tapes = proposal(record, arm, shift, limits, weights)
                run.grade(row, record, tapes, t, job, replay, (long, sim, arena), hand, case)
                rows.append(row)
                if len(rows) in (180, 293, 408):
                    print(len(rows), [sum(r['wins'][0][r['index'][k]] for r in rows) for k in ROLES],
                          cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    run.native.study.save(OUT, dict(rows=rows, roles=ROLES, pins=pins(files),
                                  weights=weights.tolist(), limits=limits.tolist(), cpu=cpu()))


def teach(rows, omitted):
    net = {-1: 0, 1: 0}
    for r in rows:
        if r['panel'] != omitted and r['side']:
            net[r['side']] += int(r['wins'][0][2])-int(r['wins'][0][0])
    return net


def score():
    from scripts.experimental import tt1065_rotary_transfer as body
    data = read(OUT)
    files = {Path(__file__), OUT, *map(Path, data['pins'])}
    assert all(digest(k) == h for k, h in data['pins'].items())
    games, _, public = run.public_cases(files)
    weights = run.tracking.practice(games).weights()
    np.testing.assert_array_equal(weights, data['weights'])
    arm = body.Arm()
    with np.load(scoring.SHIFT) as z:
        shift = z['shift']
    rows = data['rows']
    learned = {p: teach(rows, p) for p in (1829, 914, 1102)}
    for r, record in zip(rows, public, strict=True):
        info, tapes = proposal(record, arm, shift, np.array(data['limits']), weights)
        assert info == {k: r[k] for k in info}
        np.testing.assert_array_equal(tapes, r['tapes'])
        assert len(r['wins']) == (9 if len(set(r['wins'][0])) > 1 else 3)
        assert not np.any(np.asarray(r['wins']) & ~np.asarray(r['hits']))
        for name, sign in [('learned', 1), ('swapped', -1)]:
            r['index'][name] = int(learned[r['panel']].get(sign*r['side'], 0) > 0)
    roles = (*ROLES, 'learned', 'swapped')
    groups = {name: review.summary([r for r in rows if r['panel'] in indices], roles)
              for name, indices in [('main', [1829]), ('prior', [914, 1102]),
                                    ('914', [914]), ('1102', [1102]), ('all', [1829, 914, 1102])]}
    stats = groups['all']['stats']
    d = stats['down']
    gates = dict(both=all(groups[k]['stats']['down']['control']['net'] > 0 for k in ('main', 'prior')),
                 protect=d['control']['losses'] == 0,
                 previous=d['legal'] >= json.loads(review.RESULT.read_bytes())['combined']['stats']['previous']['legal'],
                 smoother=any(d['movement']['measured'][k] < stats['raw_down']['movement']['measured'][k]
                              for k in ('jerk', 'rapid_rate')))
    out = dict(groups=groups, teaching=learned, gates=gates, advance=all(gates.values()),
               cpu=cpu(), native_cpu=data['cpu'], pins=pins(files))
    with RESULT.open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(gates, cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    {'native': native, 'score': score}[sys.argv[1]]()
