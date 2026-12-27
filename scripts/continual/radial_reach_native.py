"""CL1879. Independent native verification of rounded lateral interventions."""
import os
from pathlib import Path
import sys

import numpy as np

from . import radial_reach as policy
from . import return_opportunity_native as source
from .radial_reach import PLAN, LOCK, OUT, REPORT, K
from .return_opportunity_native import HEIGHTS, study, cpu, pins, read, digest


def inputs(files):
    assert digest(PLAN) == LOCK
    files.update((Path(policy.__file__), Path(__file__), PLAN, Path(source.__file__)))
    return source.inputs(files)


def proposals(data, limits, arm):
    cases, shift, bank, replay, archive = data
    np.testing.assert_array_equal(limits, archive['limits'])
    previous = None
    for (panel, i, (s, p, at, j, req, h)), old in zip(cases, archive['rows'], strict=True):
        if previous != panel:
            histories = [policy.Travel(), policy.Travel()]
        previous = panel
        assert (panel, i, j, at) == tuple(old[k] for k in ('panel', 'i', 'j', 'at'))
        ref = np.asarray(p['obs'][at][3][:5])
        np.testing.assert_array_equal(ref, h['ref'][:5])
        f, rev = np.asarray(req['choice']['f']), req['revision']
        base = replay(bank, f, ref, limits, rev)
        long = rev['length'] > 4
        assert not long or not rev['changed']
        n = old['verified']
        np.testing.assert_array_equal(base[:n], np.array(p['actions'][at:at+n])[:, :5])
        row = dict(panel=panel, i=i, j=j, key=old['key'], at=at, origin=ref.tolist(),
                   verified=n, forecast=f.tolist(), length=rev['length'])
        batches = []
        for key, role, history in zip(('', 'raw_'), ('grid_base', 'base'), histories, strict=True):
            idx = old['index'][role]
            prefix = np.asarray(old['q'][idx][:K+1])[:, 0]
            actions, info = policy.movements(history, f, ref, limits, base, prefix, arm, shift, long)
            index, batch = policy.pack(actions, ref, limits, role == 'grid_base')
            np.testing.assert_array_equal(batch[0], old['tapes'][idx])
            row[key+'index'] = index
            row[key+'details'] = info
            row[key+'pan'] = prefix.tolist()
            row[key+'tapes'] = batch.tolist()
            batches.append(batch)
        yield row, batches, old, (s, p, at, req, p['placements']['delivered'][j])


def evaluate(proof, row, batches, old, item):
    grid, raw = batches
    _, p, at, _, receipt = item
    a, b = (old['index'][k] for k in ('grid_base', 'base'))
    row.update(wins=[], hits=[], raw_wins=[])
    for i, height in enumerate(HEIGHTS):
        changed = i > 0 and len(set(row['wins'][0])) > 1
        if i >= 3 and not changed:
            break
        # At nominal height verify both prefixes. Check all unrounded
        # alternatives only where rounded grades differ at nominal.
        x = np.concatenate((grid, raw[:1])) if not i else (
            np.concatenate((grid, raw)) if changed else grid)
        out, q, steps = proof(x, height)
        w = out['legal'].astype(bool)
        h = out['approach'][:, 18] == 1
        row['wins'].append(w[:len(grid)].tolist())
        row['hits'].append(h[:len(grid)].tolist())
        if i < 3:
            assert w[0] == old['wins'][i][a] and h[0] == old['hits'][i][a]
        if not i:
            assert w[-1] == receipt['near_landed'] == old['wins'][0][b]
            assert h[-1] == (receipt['near_contact'] is not None)
            assert min(steps) > K
            assert np.all(q[:-1, :K+1] == q[0, :K+1])
            for k, m in ((0, a), (-1, b)):
                np.testing.assert_array_equal(q[k, :steps[k]], old['q'][m])
            np.testing.assert_allclose(q[-1, :K+1], [v[2][:5] for v in p['obs'][at:at+K+1]],
                                       rtol=0., atol=1.e-10)
            row.update(raw_base=bool(w[-1]), steps=steps[:-1],
                       q=[v[:n].tolist() for v, n in zip(q[:-1], steps[:-1], strict=True)])
            for k in ('approach', 'exit', 'landing'):
                row[k] = [np.where(np.isfinite(v), v, None).tolist() for v in out[k][:-1]]
            if len(set(row['wins'][0])) > 1:
                unrounded, paths, _ = proof(raw, 0.)
                assert np.all(paths[:, :K+1] == q[-1, :K+1])
                row['raw_wins'].append(unrounded['legal'].astype(bool).tolist())
                assert row['raw_wins'][0][0] == row['raw_base']
        elif changed:
            row['raw_wins'].append(w[len(grid):].tolist())


def main():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay

    if OUT.exists() or REPORT.exists():
        raise FileExistsError('CL1879 evidence already present')
    assert os.sched_getaffinity(0) == {3} and os.environ['OMP_THREAD_LIMIT'] == '1'
    files = {long.C.L.F.CPP, body.MODEL}
    files.update(Path(m.__file__) for m in (long, t, body, job, job.fork, replay))
    data = inputs(files)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, 3, np.zeros(3))
    limits = hand.limits[:, :5]
    rows, checks, pilot = [], 0, None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for row, batches, old, item in proposals(data, limits, body.Arm()):
                if cpu() >= 290:
                    break
                s = item[0]
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)

                def proof(x, mm):
                    nonlocal checks
                    start = t.A.shifted(arena, cut, mm/1000.) if mm else cut
                    padded = np.pad(x, ((0, 0), (0, replay.model.HORIZON-46), (0, 0)))
                    checks += len(x)
                    return replay.proof(job, (long, sim, arena), start, padded)

                evaluate(proof, row, batches, old, item)
                rows.append(row)
                if len(rows) == 12:
                    pilot = dict(cases=len(rows), checks=checks, cpu=cpu())
                if len(rows) in (1, 12) or len(rows) % 50 == 0:
                    print(len(rows), checks, cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    study.archive.run.save(OUT, dict(rows=rows, pins=pins(files), limits=limits.tolist(),
                                    pilot=pilot, heights=HEIGHTS, checks=checks, cpu=cpu()))
    print('complete', len(rows), checks, cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
