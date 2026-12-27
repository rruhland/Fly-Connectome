"""CL1837. Smooth the original joint increment while preserving the issued travel."""
from pathlib import Path
import json
import os
import sys

import numpy as np

from . import after_bounce_challenge as challenge
from .after_bounce_challenge import native, test, scoring, ROOT, read, pins, digest, cpu

PLAN = ROOT / 'TRAVEL.md'
OUT = ROOT / 'travel.json.gz'
RESULT = ROOT / 'travel.json'
ROLES = ('base', 'pulse', 'filter', 'edge', 'both')


def filter_rates(tape, start, end):
    """Least squares on second differences with displacement constrained per axis."""
    assert start >= 2 and start < end <= len(tape)
    window = np.pad(tape, ((0, 2), (0, 0)))[start-2:end+2]
    matrix = np.diff(np.eye(len(window)), n=2, axis=0)[:, 2:-2]
    # The final row and column enforce zero summed correction.
    n = end-start
    system = np.ones((n+1, n+1))
    system[n, n] = 0.
    system[:n, :n] = matrix.T@matrix
    rhs = np.vstack((-matrix.T@np.diff(window, n=2, axis=0), np.zeros((1, 5))))
    adjusted = tape.copy()
    adjusted[start:end] += np.linalg.solve(system, rhs)[:n]
    return np.clip(adjusted, -.8, .8)


def variants(row):
    m = row['index']['fresh']
    if not m:
        return None
    t = row.get('renewal', row['k'])
    d = row['details']['fresh']
    edge = .076 < d['radius'] <= .096
    base, pulse = (np.array(row['tapes'][i]) for i in (0, m))
    smooth = filter_rates(pulse, t, d['end'])
    assert np.array_equal(smooth[:t], base[:t])
    debt = float(np.linalg.norm(np.sum(smooth-pulse, axis=0)))
    info = dict(i=row['i'], j=row['j'], k=t, edge=edge, debt=debt, verified=row['verified'],
                index=dict(base=0, pulse=1, filter=2, edge=int(edge), both=2*int(edge)))
    return info, np.stack((base, pulse, smooth))


def run():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from . import braking_credit as job, late_meeting_drive as replay
    from . import stroke_states as states, swing_states as swing, packet_duel_native as old
    assert not OUT.exists()
    files = {PLAN, OUT.parent/'wait.json', challenge.RESULTS, test.TRIALS, challenge.OUT,
             Path(__file__), Path(test.__file__), Path(scoring.__file__), Path(challenge.__file__)}
    _, first = native.inputs(files)
    later = [(panel, i, case) for panel, i, case in old.cases(states, swing, files)
             if panel != 909 and case[3]]
    later.sort(key=lambda x: (x[0], x[1], x[2][3]))
    extra = [(s, p, at, req, p['placements']['delivered'][j])
             for _, _, (s, p, at, j, req, h) in later]
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for group, path, cases in (('main', test.TRIALS, first), ('other', challenge.OUT, extra)):
                previous = read(path)
                assert all(digest(k) == h for k, h in previous['pins'].items())
                files.update(map(Path, previous['pins']))
                for old_row, case in zip(previous['rows'], cases, strict=True):
                    result = variants(old_row)
                    if result is None:
                        continue
                    row, tapes = result
                    s = case[0]
                    assert case[2] == old_row['at'] and case[4]['leg'] == row['j']
                    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                    cut = long.P.cache._Cut(s['state'], False, args)
                    native.evaluate(t, job, replay, (long, sim, arena), cut, tapes, row, case)
                    m = old_row['index']['fresh']
                    for j, idx in enumerate((0, m)):
                        np.testing.assert_array_equal(old_row['q'][idx], row['q'][j])
                        assert all(a[idx] == b[j] for a, b in zip(old_row['wins'], row['wins']))
                    rows.append(dict(group=group, **row))
                    if len(rows) % 20 == 0:
                        print(len(rows), cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    native.study.save(OUT, dict(rows=rows, pins=pins(files), cpu=cpu()))


def summary(rows, previous):
    active = iter(rows)
    for r in previous:
        result = variants(r)
        if result is not None:
            old = next(active)
            info, tapes = result
            assert info == {k: old[k] for k in info}
            np.testing.assert_array_equal(tapes, old['tapes'])
    assert next(active, None) is None
    total = scoring.awards(previous, 'wins', 'base')
    baseline = scoring.awards(rows, 'wins', 'base')
    stats = {}
    for role in ROLES:
        win = scoring.awards(rows, 'wins', role)
        stats[role] = dict(legal=int(total[:, 0].sum()+win[:, 0].sum()-baseline[:, 0].sum()),
                           stable=int(total.min(1).sum()+win.min(1).sum()-baseline.min(1).sum()),
                           motion=scoring.movement(rows, role), contrast=scoring.contrast(rows, role))
    compare = {role: scoring.contrast(rows, role, orig) for role, orig in
               (('filter', 'pulse'), ('both', 'edge'))}
    return dict(stats=stats, compare=compare, active=len(rows), edge=sum(r['edge'] for r in rows),
                clipped=sum(r['debt'] > 1.e-10 for r in rows), max_debt=max(r['debt'] for r in rows),
                reissued=sum(len(r['tapes'])*len(r['wins']) for r in rows))


def score():
    d = read(OUT)
    assert all(digest(k) == h for k, h in d['pins'].items())
    result = {}
    for group, path in (('main', test.TRIALS), ('other', challenge.OUT)):
        rows = [r for r in d['rows'] if r['group'] == group]
        result[group] = summary(rows, read(path)['rows'])
    result.update(cpu=cpu(), active_cpu=d['cpu'], pins=pins({OUT, Path(__file__), *map(Path, d['pins'])}))
    with RESULT.open('x') as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    {'run': run, 'score': score}[sys.argv[1]]()
