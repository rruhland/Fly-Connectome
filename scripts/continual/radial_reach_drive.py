"""CL1879 follow-up. Reverse wrist motion at a retained radial offset."""
import os
from pathlib import Path
import sys

import numpy as np

from . import radial_reach_native as native
from .radial_reach import K, ROOT, SPEEDS, grid
from .radial_reach_native import HEIGHTS, study, cpu, pins, read, digest

PLAN = ROOT/'DRIVE.md'
LOCK = 'e0ac891a5fd2a73987fbd6e3ae8b97985ac45dd1a058e454bbdbd099bb234a62'
SOURCE = 'b745431e883c61b74e9a5cef49f6d72d8d99fce38e18b445a40f37456187209f'
OUT = ROOT/'drive.json.gz'
REPORT = ROOT/'drive.json'
ROLES = ('base', *SPEEDS, 'still', 'old_roll', 'reverse', 'original')
DENSE = tuple(i/20. for i in range(-20, 21))


def command(base, delta, clock, step, role):
    """Cubic flex extension, then smooth deceleration over four reads."""
    if role == 'original':
        return native.policy.pulse(base, np.asarray([step]), clock, delta, 0)
    seconds = clock-K
    x = np.arange(len(base)+1)-K
    y = np.clip(x/seconds, 0., 1.)
    z = np.clip(x-seconds, 0., 4.)
    scale = {'still': 0., 'reverse': -1.}.get(role, 1.)
    rate = -2.4*delta[3]*scale/seconds
    target = delta.copy()
    if role != 'old_roll':
        target[4] = np.clip(target[4]*(.8/.6), -.24, .24)
    offset = (y*y*(3.-2.*y))[:, None]*target
    offset[:, 3] += rate*(seconds*y*y*(y-1.)+z-z*z/8.)
    return np.clip(base+np.diff(offset, axis=0)/step, -.8, .8)


def decision(base, info, ref, limits, rounded):
    """Use the prior public movement calculation, never grades or post-pulse data."""
    index, batch = {}, []
    for name in ROLES:
        role = name if name in SPEEDS else 'carry'
        u = base
        if name != 'base' and 'time' in info:
            delta = np.asarray(info['delta'][role])
            if np.any(delta):
                u = command(base, delta, info['time'], limits[0], name)
        if rounded:
            u = grid.quantize(ref, limits, u)
        i = next((i for i, v in enumerate(batch) if np.array_equal(u, v)), len(batch))
        if i == len(batch):
            batch.append(u)
        index[name] = i
    tapes = np.stack(batch)
    assert np.all(tapes[:, :K] == tapes[0, :K]) and np.max(abs(tapes)) <= .8
    return index, tapes


def proposals(old, limits):
    row = {k: old[k] for k in ('panel', 'i', 'j', 'key', 'at', 'origin', 'pan', 'raw_pan')}
    batches = []
    for prefix in ('', 'raw_'):
        index, batch = decision(np.asarray(old['raw_tapes'][0]), old[prefix+'details'],
                                np.asarray(old['origin']), limits, not prefix)
        for k, v in (('base', 'base'), ('original', 'carry')):
            np.testing.assert_array_equal(batch[index[k]], old[prefix+'tapes'][old[prefix+'index'][v]])
        row[prefix+'index'] = index
        row[prefix+'tapes'] = batch.tolist()
        batches.append(batch)
    return row, batches


def primary(files):
    assert digest(PLAN) == LOCK and digest(native.OUT) == SOURCE
    prior = read(native.OUT)
    assert all(digest(k) == h for k, h in prior['pins'].items())
    files.update({PLAN, native.OUT, native.REPORT, Path(__file__), *map(Path, prior['pins'])})
    assert len(prior['rows']) == 228
    return prior


def gains(row):
    return not row['wins'][0][0] and not row['raw_base'] and all(
        all(w[row[p+'index']['carry']] for w in row[p+'wins']) for p in ('', 'raw_'))


def evaluate(row, batches, old, proof):
    if len(batches[0]) == 1:
        assert len(old['tapes']) == 1
        row.update({k: old[k] for k in ('steps', 'q', 'hits', 'wins', 'exit', 'landing',
                                         'approach', 'raw_base', 'raw_wins')})
        return
    grid_batch, raw = batches
    n = len(grid_batch)
    x = np.concatenate(batches)
    row.update(wins=[], hits=[], raw_wins=[], raw_base=old['raw_base'])
    for i, height in enumerate(HEIGHTS):
        out, q, steps = proof(x, height)
        w, h = out['legal'].astype(bool), out['approach'][:, 18] == 1
        row['wins'].append(w[:n].tolist())
        row['raw_wins'].append(w[n:].tolist())
        row['hits'].append(h[:n].tolist())
        if i < len(old['wins']):
            for a, b in (('base', 'base'), ('original', 'carry')):
                assert w[row['index'][a]] == old['wins'][i][old['index'][b]]
                assert h[row['index'][a]] == old['hits'][i][old['index'][b]]
        if not i:
            assert w[n] == old['raw_base'] and min(steps) > K
            np.testing.assert_array_equal(q[0, :steps[0]], old['q'][0])
            assert np.all(q[:n, :K+1] == q[0, :K+1]) and np.all(q[n:, :K+1] == q[n, :K+1])
            np.testing.assert_array_equal(q[n, :K+1, 0], old['raw_pan'])
            row.update(steps=steps[:n], q=[v[:i].tolist() for v, i in zip(q[:n], steps[:n], strict=True)])
            for k in ('approach', 'exit', 'landing'):
                row[k] = [np.where(np.isfinite(v), v, None).tolist() for v in out[k][:n]]
    if gains(row):
        probe = np.stack((x[0], x[row['index']['carry']], x[n], x[n+row['raw_index']['carry']]))
        row['dense'] = [proof(probe, h)[0]['legal'].astype(bool).tolist() for h in DENSE]


def main():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from . import braking_credit as job, late_meeting_drive as replay
    if OUT.exists() or REPORT.exists():
        raise FileExistsError('CL1879 evidence already present')
    assert os.sched_getaffinity(0) == {3} and os.environ['OMP_THREAD_LIMIT'] == '1'
    files = set()
    archive = primary(files)
    cases = native.inputs(files)[0]
    arena, hand, sim, stock, guard = job.engine.access.setup(t, 3, np.zeros(3))
    limits = hand.limits[:, :5]
    np.testing.assert_array_equal(limits, archive['limits'])
    rows, checks, pilot = [], 0, None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for old, (panel, i, (s, p, at, j, req, h)) in zip(archive['rows'], cases, strict=True):
                if cpu() > 220.:
                    break
                assert (panel, i, j, at) == tuple(old[k] for k in ('panel', 'i', 'j', 'at'))
                row, batches = proposals(old, limits)
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)

                def proof(x, mm):
                    nonlocal checks
                    start = t.A.shifted(arena, cut, mm/1000.) if mm else cut
                    padded = np.pad(x, ((0, 0), (0, replay.model.HORIZON-46), (0, 0)))
                    checks += len(x)
                    return replay.proof(job, (long, sim, arena), start, padded)

                evaluate(row, batches, old, proof)
                rows.append(row)
                if len(rows) == 12:
                    pilot = dict(cases=len(rows), checks=checks, cpu=cpu())
                if len(rows) in (1, 12) or len(rows) % 50 == 0:
                    print(len(rows), checks, cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    study.archive.run.save(OUT, dict(rows=rows, pins=pins(files), limits=limits.tolist(),
                                    pilot=pilot, heights=HEIGHTS, dense=DENSE, checks=checks, cpu=cpu()))
    print('complete', len(rows), checks, cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
