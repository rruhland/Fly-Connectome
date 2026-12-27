"""CL1900. Matched historical table cuts, for offline diagnostics only."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import sys

import numpy as np

from . import after_bounce_native as native, pulse_feedback as grid, drive_stagger as policy
from .after_bounce_native import read, pins, digest, cpu, study
from .drive_stagger import GRID, ZERO, OUT, PREFIX, PROTOCOL, LOCK

PANEL = Path('artifacts/cl1897_rally_sensitivity/panel.json')


def inputs(files):
    assert digest(PROTOCOL) == LOCK
    archive = json.loads(PANEL.read_bytes())
    assert all(digest(k) == v for k, v in archive['pins'].items())
    files.update((PROTOCOL, PANEL, native.OUT, Path(__file__), *map(Path, archive['pins'])))
    _, cases = native.inputs(files)
    old = read(native.OUT)
    assert all(digest(k) == v for k, v in old['pins'].items())
    files.update(map(Path, old['pins']))
    shared = archive['summary']['identical']
    for (s, p, at, req, outcome), row in zip(cases, old['rows'], strict=True):
        i, j = int(s['i']), int(s['j'])
        assert (i, j, at) == tuple(row[k] for k in ('i', 'j', 'at'))
        np.testing.assert_array_equal(s['proposal'], row['tapes'][0])
        if i in shared:
            fixed = read(f'artifacts/cl1790_fresh_effort/fixed-{i}.json.gz')['game']['points'][-1]
            for name in ('actions', 'obs', 'events', 'placements'):
                assert fixed[name] == p[name]
        row['shared'] = i in shared
    return cases, old


@contextmanager
def court(files, old):
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from . import braking_credit as job, late_meeting_drive as replay
    assert os.sched_getaffinity(0) == {2}
    files.update(Path(m.__file__) for m in (policy, grid, grid.sensor, native, study, job,
                                            job.fork, replay, long, t, t.A))
    arena, hand, sim, stock, guard = job.engine.access.setup(t, 2, np.zeros(3))
    limits = hand.limits[:, :5]
    np.testing.assert_array_equal(limits, old['limits'])
    checks = []

    def proof(s, x, mm):
        args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
        cut = long.P.cache._Cut(s['state'], False, args)
        start = t.A.shifted(arena, cut, mm/1000.) if mm else cut
        padded = np.pad(x, ((0, 0), (0, replay.model.HORIZON-46), (0, 0)))
        checks.append(len(x))
        return replay.proof(job, (long, sim, arena), start, padded)

    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            yield limits, proof, checks
    finally:
        arena.close()
        stock.close()


def verify(row, out, q, steps, idx):
    assert out['legal'][idx] == row['wins'][0][0]
    assert (out['approach'][idx, 18] == 1) == row['hits'][0][0]
    np.testing.assert_array_equal(q[idx, :steps[idx]], row['q'][0])


def search(row, case, limits, proof):
    s, p, at, _, outcome = case
    ref = np.array(p['obs'][at][3][:5])
    tapes = np.stack([policy.shift(s['proposal'], *d) for d in GRID])
    out, q, steps = proof(s, tapes, 0.)
    verify(row, out, q, steps, ZERO)
    assert min(steps) > PREFIX and (q[:, :PREFIX+1] == q[:1, :PREFIX+1]).all()
    wins, hit = out['legal'].astype(bool), out['approach'][:, 18] == 1
    assert wins[ZERO] == outcome['near_landed'] and not wins[ZERO]
    chosen = np.union1d([ZERO], np.flatnonzero(wins))
    robust = wins.copy()
    tests = []
    for rounded in (False, True):
        x = tapes[chosen]
        if rounded:
            x = np.stack([grid.quantize(ref, limits, tape) for tape in x])
        for mm in ([0., -1., 1.] if rounded else [-1., 1.]):
            grades, _, _ = proof(s, x, mm)
            credited = grades['legal'].astype(bool)
            tests.append(dict(rounded=rounded, mm=mm, legal=credited.tolist()))
            robust[chosen] &= credited
    return dict(i=row['i'], j=row['j'], at=at, forecast=row['early'], wins=wins.tolist(),
                hit=hit.tolist(), checked=chosen.tolist(), tests=tests, robust=robust.tolist())


def run():
    assert not OUT.exists()
    files = set()
    cases, old = inputs(files)
    rows = []
    with court(files, old) as (limits, proof, checks):
        for row, case in zip(old['rows'], cases, strict=True):
            if row['shared'] and not row['wins'][0][0]:
                step = search(row, case, limits, proof)
                print(row['i'], sum(step['hit']), sum(step['wins']),
                      [g for g, z in zip(GRID, step['robust']) if z], sum(checks), cpu(), flush=True)
                rows.append(step)
    assert len(rows) == 9
    study.save(OUT, dict(rows=rows, grid=GRID, pins=pins(files), checks=sum(checks), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
