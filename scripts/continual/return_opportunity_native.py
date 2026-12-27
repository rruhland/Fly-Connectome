"""CL1868. Matched historical native branches, checked by separate tape replay."""
import os
from pathlib import Path
import sys

import numpy as np

from . import return_opportunity as policy, stroke_update_slide as previous
from .return_opportunity import HEIGHTS, PLAN, LOCK, OUT, RESULT
from .stroke_update_slide import cpu, digest, read, pins, study

SOURCE = '7efe06a43dfde167215547fb4c97f0b0d3bf72602d28388845cc979cb395ca45'


def inputs(files):
    assert digest(PLAN) == LOCK and digest(previous.OUT) == SOURCE
    base = read(previous.OUT)
    assert all(digest(k) == h for k, h in base['pins'].items())
    files.update((PLAN, previous.OUT, *map(Path, base['pins'])))
    files.update(Path(m.__file__) for m in (policy, previous, study, study.archive))
    files.add(Path(__file__))
    cases, _, shift, bank, replay = previous.inputs(files)
    return cases, shift, bank, replay, base


def proposals(source, limits, arm):
    cases, shift, bank, replay, base = source
    np.testing.assert_array_equal(limits, base['limits'])
    for case, old in zip(cases, base['rows'], strict=True):
        panel, i, (s, p, at, j, req, h) = case
        assert (panel, i, j, at) == tuple(old[k] for k in ('panel', 'i', 'j', 'at'))
        ref = np.asarray(p['obs'][at][3][:5])
        np.testing.assert_array_equal(ref, h['ref'][:5])
        f, rev = np.asarray(req['choice']['f']), req['revision']
        long_history = rev['length'] > 4
        assert not long_history or not rev['changed']
        stock = replay(bank, f, ref, limits, rev)
        obs = study.window(p, at, req)
        np.testing.assert_array_equal(stock[:len(obs)], np.array(p['actions'][at:at+len(obs)])[:, :5])
        choices, info = policy.alternatives(stock, f, ref, limits, arm, shift, long_history)
        index, batch = policy.unique(choices, ref, limits)
        assert batch.shape[1:] == (46, 5) and abs(batch).max() <= .8
        np.testing.assert_array_equal(stock, old['tapes'][old['index']['base']])
        np.testing.assert_array_equal(batch[0], old['tapes'][old['index']['grid_base']])
        row = dict(panel=panel, i=i, j=j, key=old['key'], at=at, index=index,
                   origin=ref.tolist(), verified=len(obs), details=info, tapes=batch.tolist())
        yield row, batch, choices, old, (s, p, at, req, p['placements']['delivered'][j])


def evaluate(proof, row, batch, choices, old, item):
    _, p, tick, _, receipt = item
    row.update(wins=[], hits=[], extra={})
    for i, height in enumerate(HEIGHTS[:3]):
        x = np.concatenate((batch, choices['base'][None])) if not i else batch
        out, q, steps = proof(x, height)
        wins, hits = out['legal'].astype(bool), out['approach'][:, 18] == 1
        row['wins'].append(wins[:len(batch)].tolist())
        row['hits'].append(hits[:len(batch)].tolist())
        idx = old['index']['grid_base']
        assert wins[0] == old['wins'][i][idx] and hits[0] == old['hits'][i][idx]
        if i == 0:
            assert wins[-1] == receipt['near_landed']
            assert hits[-1] == (receipt['near_contact'] is not None)
            n = min(row['verified'], steps[-1])
            if receipt['near_contact']:
                n = min(n, receipt['near_contact']['step']-tick)
            assert n > 0 and np.all(q[:, 0] == q[0, 0])
            history = np.asarray([obs[2] for obs in p['obs'][tick:tick+n]])
            np.testing.assert_allclose(q[-1, :n], history, atol=1.e-10, rtol=0.)
            np.testing.assert_array_equal(q[0, :steps[0]], old['q'][idx])
            row.update(measured=n, steps=steps[:-1], continuous_base=bool(wins[-1]),
                       q=[a[:b].tolist() for a, b in zip(q[:-1], steps[:-1], strict=True)])
            for k in ('approach', 'exit', 'landing'):
                row[k] = [np.where(np.isfinite(v), v, None).tolist() for v in out[k][:-1]]
    if row['wins'][0][0]:
        return
    names = [name for name, k in row['index'].items() if all(w[k] for w in row['wins'])]
    if not names:
        return
    names.insert(0, 'base')
    fresh = np.stack([choices[name] for name in names])
    rounded = batch[[row['index'][name] for name in names]]
    new, grid = [], [w[[row['index'][name] for name in names]].tolist() for w in np.asarray(row['wins'])]
    for i, height in enumerate(HEIGHTS):
        x = fresh if i < 3 else np.concatenate((fresh, rounded))
        wins = proof(x, height)[0]['legal'].astype(bool)
        new.append(wins[:len(names)].tolist())
        if i >= 3:
            grid.append(wins[len(names):].tolist())
    assert new[0][0] == row['continuous_base']
    row['extra'] = dict(names=names, continuous=new, rounded=grid)


def run():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay

    if OUT.exists() or RESULT.exists():
        raise FileExistsError('CL1868 evidence already present')
    core, = os.sched_getaffinity(0)
    assert core == 3 and os.environ.get('OMP_THREAD_LIMIT') == '1'
    files = {long.C.L.F.CPP, body.MODEL}
    files.update(Path(m.__file__) for m in (long, t, body, job, job.fork, replay))
    source = inputs(files)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows, checks = [], 0
    pilot = None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for row, batch, choices, old, item in proposals(source, limits, body.Arm()):
                if cpu() >= 249:  # Reserve 131 s for the interrupted launch.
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

                evaluate(proof, row, batch, choices, old, item)
                rows.append(row)
                if len(rows) == 12:
                    pilot = dict(n=len(rows), checks=checks, cpu=cpu())
                    assert pilot['cpu'] < 75.
                if len(rows) in (1, 12) or len(rows) % 25 == 0:
                    print('cases', len(rows), 'checks', checks, 'cpu', round(cpu(), 3), flush=True)
    finally:
        arena.close()
        stock.close()
    study.archive.run.save(OUT, dict(rows=rows, pins=pins(files), limits=limits.tolist(),
                                    pilot=pilot, heights=HEIGHTS, checks=checks, cpu=cpu()))
    print('complete', len(rows), checks, cpu(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
