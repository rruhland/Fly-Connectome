"""CL1543. Reissue CL488 second decisions in the original development simulator."""
import gzip
import json
import os
from pathlib import Path
from resource import getrusage, RUSAGE_SELF, RUSAGE_CHILDREN
import sys

import numpy as np

from . import local_drive as model, local_drive_play as play, signed_response as prior
from . import signed_response_archive as archive, signed_response_state_score as split

PANEL = archive.DATA/'cl488_fresh_revision/online/live-0.json.gz'


def cpu():
    return sum(r.ru_utime+r.ru_stime for r in map(getrusage, (RUSAGE_SELF, RUSAGE_CHILDREN)))


def check_launches():
    # Metadata only. Native starts, public observations and the motion model are separate.
    left, right = [archive.read(p)['games'] for p in (archive.GAMES, PANEL)]
    for selector in (lambda p: p['card']['id'], lambda p: p['card']['seed'],
                     lambda p: p['card']['reply_seed'],
                     lambda p: tuple(p['shot'][a+j] for a in ('pos_', 'vel_', 'w_vel_') for j in 'xyz')):
        values = [selector(g['points'][-1]) for g in left+right]
        assert len(set(values)) == len(values) == 48
    return [g['points'][-1]['card']['id'] for g in right]


def native(t, fork, env, cut, prescription, forecast, tape, height):
    center, pose, shift, limits = prescription
    actors = [play.Actor(prescription, forecast, tape, sign) for sign in (0, 1, -1)]
    shifted = t.A.shifted(env[2], cut, height) if height else cut
    out, rates, q, lengths = fork.evaluate(*env, shifted, actors)
    k = actors[0].start
    assert min(lengths) > k+4
    assert (q[:, :k+1] == q[:1, :k+1]).all() and (rates[:, :k] == rates[:1, :k]).all()
    for a in actors[1:]:
        np.testing.assert_array_equal(a.edit, actors[0].edit)
    expected = np.broadcast_to(tape, rates.shape).copy()
    expected[1, k:k+4] += actors[0].edit
    expected[2, k:k+4] -= actors[0].edit
    for i, n in enumerate(lengths):
        np.testing.assert_array_equal(rates[i, :n], np.clip(expected[i, :n], -.8, .8))
    refs = prior.references(actors[0].ref, rates[:, k:min(lengths)], limits)
    difference = refs[1:]-refs[:1]
    measured = play.motion(q[:, k:k+5], forecast, pose, shift)
    row = dict(dz=height, legal=out['legal'].astype(bool).tolist(), lengths=lengths,
               hit=(out['approach'][:, 18] == 1).tolist(), rate=rates[:, k:k+4].tolist(),
               lag=(actors[0].ref-q[0, k]).tolist(), limited=actors[0].limited,
               q=q[:, k-1:k+5].tolist(), ref=actors[0].ref.tolist(),
               ref_at=difference[:, 4].tolist(), ref_end=difference[:, -1].tolist(),
               predicted=actors[0].predicted.tolist(), measured=measured.tolist())
    return row, q[0], out


def run():
    start = cpu()
    sys.setrecursionlimit(6500)
    from . import braking_credit as job
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    protocol = play.ROOT/'PROTOCOL.md'
    assert archive.digest(protocol) == play.LOCK
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    ids = check_launches()
    practice, _, limits, pose, shift, manifest, sources = split.reverse_split()
    response, _, count = model.acquire(practice, limits)
    prescription = response, pose, shift, limits
    modules = (model, play, prior, archive, split, job, job.test, job.worker, job.cuts,
               job.cuts.recorder, job.fork, job.engine, job.engine.access, job.engine.native,
               job.engine.native.advance, job.engine.native.advance.a, long, t, t.A,
               long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E)
    files = {Path(__file__), PANEL, protocol, long.C.L.F.CPP, *sources,
             *[Path(m.__file__) for m in modules]}
    train = job.worker.training(files)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    np.testing.assert_array_equal(limits, hand.limits[:, :5])
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for slot in (0, 1):
                for cut, key, tape, info, p in job.decisions(slot, files, hand, long, train, False):
                    if info['leg'] != 1:
                        continue
                    assert ids[info['game']] == info['id']
                    trials = []
                    for height in (0., -.001, .001):
                        row, original, out = native(t, job.fork, (long, sim, arena), cut,
                                                    prescription, key[:6], tape, height)
                        if not height:
                            side = job.engine.half_table.outcome(out['legal'], out['landing'])
                            job.engine.check(p, 1, dict(side=int(side[0]), hit=row['hit'][0]))
                            tick = next(i for i in range(len(p['obs']))
                                        if np.array_equal(p['obs'][i][2], original[0]))
                            end = round(key[2]*60)-4
                            np.testing.assert_allclose(original[:end+1],
                                np.array([v[2] for v in p['obs'][tick:tick+end+1]]), atol=1e-10, rtol=0.)
                        trials.append(row)
                    rows.append(dict(**info, trials=trials))
                    print(info['game'], row['limited'], round(cpu()-start, 2), flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows) == 24
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    result = dict(rows=rows, training=manifest['practice'], intervals=count,
                  pins=pins, cpu=cpu()-start)
    path = play.ROOT/'trials.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(result, separators=(',', ':'), allow_nan=False).encode(),
                              mtime=0))


if __name__ == '__main__':
    run()
