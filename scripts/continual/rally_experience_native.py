"""CL1888. Paired direct strokes on matched, historical native incoming states."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import rally_experience as policy
from .rally_experience import PLAN, LOCK, TRIALS, REPORT
from .rally_reuse_screen import digest, pins


def roster(files):
    from . import stroke_states, swing_states, packet_duel_native, stroke_attribution

    assert digest(PLAN) == LOCK
    files.update((PLAN, policy.SHIFT, Path(__file__)))
    files.update(Path(m.__file__) for m in (policy, policy.motor,
                 stroke_attribution.practice.fit, policy.rounding, policy.rounding.sensor,
                 stroke_states, swing_states, packet_duel_native, stroke_attribution,
                 stroke_attribution.prior, stroke_states.capture, stroke_states.source))
    bank, excluded, _ = stroke_attribution.prior.training(files)
    with np.load(policy.SHIFT) as z:
        shift = z['shift']
    cases = [x for x in packet_duel_native.cases(stroke_states, swing_states, files) if x[2][3]]
    cases.sort(key=lambda x: (x[0], x[1], x[2][3]))
    ids = set(excluded)
    for panel, size in ((909, 159), (914, 113), (1102, 115)):
        keys = [(i, c[3], c[1]['card']['id']) for p, i, c in cases if p == panel]
        assert len(set(keys)) == len(keys) == size
        launches = {k[2] for k in keys}
        assert len(launches) == 24 and launches.isdisjoint(ids)
        ids.update(launches)
    return cases, bank, shift, stroke_attribution.replay


def prepare(case, bank, shift, replay, limits, arm):
    panel, game, (_, point, at, leg, req, h) = case
    ref = np.asarray(point['obs'][at][3][:5])
    np.testing.assert_array_equal(ref, h['ref'][:5])
    cue = np.asarray(req['choice']['f'])
    original = replay(bank, cue, ref, limits, req['revision'])
    n = min(46, len(point['actions'])-at, req.get('recovery', req['tick']+46)-req['tick'])
    assert n > 0
    np.testing.assert_array_equal(original[:n], np.array(point['actions'][at:at+n])[:, :5])
    row = dict(panel=panel, game=game, leg=leg, launch=point['card']['id'], at=at, verified=n,
               cue=cue.tolist(), ref=ref.tolist(), distances=[])
    if panel == 909:
        specs = [(translate, 0) for translate in (-.1, -.05, 0., .05, .1)]
    else:
        row['bias'] = (.060 if panel == 914 else -.040)*(-1 if game//8 == 1 else 1)
        specs = [(dx, k) for dx in (row['bias'], 0.) for k in range(3)]
    tapes = []
    for dx, k in specs:
        observed = policy.translate(cue, dx)
        u, code = policy.issue(bank, observed, ref, limits, k)
        g = policy.radii(arm, shift, ref, cue if panel == 909 else observed, code)
        row['distances'].append(g.tolist())
        tapes.append(u)
    batch = np.stack(tapes)
    assert np.max(abs(batch)) <= .8+1.e-12
    row.update(tapes=batch.tolist())
    return row, batch, original


def run():
    from . import braking_credit as job, late_meeting_drive as replay
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body

    if TRIALS.exists() or REPORT.exists():
        raise FileExistsError('saved CL1888 results')
    assert os.sched_getaffinity(0) == {2} and os.environ['OMP_THREAD_LIMIT'] == '1'
    modules = (job, job.fork, job.engine, job.engine.native, job.engine.native.advance,
               job.engine.access, replay, replay.model, long, long.P.cache, long.C, long.C.B,
               long.C.L.F, long.P.E, t, t.A, body)
    files = {body.MODEL, long.C.L.F.CPP, *[Path(m.__file__) for m in modules]}
    cases, bank, shift, decoder = roster(files)
    arm = body.Arm()
    arena, hand, sim, stock, guard = job.engine.access.setup(t, 2, np.zeros(3))
    limits = hand.limits[:, :5]
    rows, checks, gate = [], 0, None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for case in cases:
                if process_time() > 390.:
                    break
                if case[0] == 1102 and gate is None:
                    prior = policy.practice(rows)
                    seen = [r for r in rows if r['panel'] == 914]
                    gate = {k: sum(a['legal'] for a in policy.history(seen, prior, k, 'stress'))
                            for k in ('carry', 'frozen')}
                    print('gate', gate, process_time(), flush=True)
                    if gate['carry'] < gate['frozen']+2:
                        break
                row, batch, original = prepare(case, bank, shift, decoder, limits, arm)
                _, _, (s, point, at, leg, req, _) = case
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                row.update(wins=[], hits=[])
                for dz in ((0.,) if case[0] == 909 else (0., -.001, .001)):
                    start = t.A.shifted(arena, cut, dz) if dz else cut
                    x = batch if dz else np.concatenate((batch, original[None]))
                    x = np.pad(x, ((0, 0), (0, replay.model.HORIZON-46), (0, 0)))
                    out, q, steps = replay.proof(job, (long, sim, arena), start, x)
                    checks += len(x)
                    awards, touches = out['legal'].astype(bool), out['approach'][:, 18] == 1
                    row['wins'].append(awards[:len(batch)].tolist())
                    row['hits'].append(touches[:len(batch)].tolist())
                    if not dz:
                        receipt = point['placements']['delivered'][leg]
                        assert awards[-1] == receipt['near_landed']
                        assert touches[-1] == (receipt['near_contact'] is not None)
                        assert np.all(q[:, 0] == q[0, 0])
                        row.update(original=bool(awards[-1]), steps=steps[:-1],
                                   q=[a[:b].tolist() for a, b in zip(q[:-1], steps[:-1], strict=True)])
                rows.append(row)
                if len(rows) in (1, 12, 159) or len(rows) % 25 == 0:
                    print(len(rows), checks, process_time(), flush=True)
    finally:
        arena.close()
        stock.close()
    data = dict(rows=rows, limits=limits.tolist(), pins=pins(files), gate=gate,
                checks=checks, cpu=process_time())
    with TRIALS.open('xb') as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(',', ':')).encode(),
                              compresslevel=4, mtime=0))
    print('complete', len(rows), checks, process_time())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
