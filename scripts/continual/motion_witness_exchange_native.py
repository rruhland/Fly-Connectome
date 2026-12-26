"""CL1566. Exchange the incoming ball and observed cue at the next decision."""
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import motion_witness_exchange as study, signed_response_archive as archive
from .motion_witness import ROOT


def exchange(arena, body, flight):
    """Evaluator only. Preserve all non-ball coordinates with the receiving body."""
    p, v = arena._ball_joint, arena._ball_dof
    flight.restore(arena)
    pos = arena.data.qpos[p:p+7].copy()
    vel = arena.data.qvel[v:v+6].copy()
    body.restore(arena)
    arena.data.qpos[p:p+7] = pos
    arena.data.qvel[v:v+6] = vel
    return type(body).capture(arena, body.args)


def compare(env, job, hand, bank, memory, pair):
    long, sim, arena = env
    cuts, keys = [], []
    for s, p, tick, j, r, h in pair:
        assert not s['received'] and not s['latch'] and r['revision']['length'] > 4
        args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
        cuts.append(long.P.cache._Cut(s['state'], False, args))
        keys.append(np.array(r['choice']['f']))
    assert len({c[3] for c in pair}) == 1
    results = []
    for a, body in enumerate(cuts):
        s, p, tick, j, r, h = pair[a]
        tapes = [memory.read(bank, key, np.array(h['ref']), hand.limits) for key in keys]
        actors = [lambda i, q, ref, u=u: u[i] for u in tapes]
        for b, flight in enumerate(cuts):
            cut = exchange(arena, body, flight)
            out, u, q, steps = job.fork.evaluate(*env, cut, actors)
            hit = out['approach'][:, 18] == 1
            if a == b:
                np.testing.assert_array_equal(cut.state, body.state)
                side = job.engine.half_table.outcome(out['legal'], out['landing'])
                job.engine.check(p, j, dict(side=int(side[a]), hit=bool(hit[a])))
                n = min(steps[a], len(p['actions'])-tick, r.get('recovery', tick+46)-tick)
                np.testing.assert_array_equal(u[a, :n], np.array(p['actions'][tick:tick+n])[:, :5])
                np.testing.assert_allclose(q[a, :n], [v[2] for v in p['obs'][tick:tick+n]],
                                           atol=1.e-10, rtol=0.)
            results.append(dict(body=a, ball=b, hit=hit.tolist(), legal=out['legal'].astype(bool).tolist()))
    return dict(leg=j, keys=np.array(keys).tolist(), results=results,
                q_gap=float(np.linalg.norm(cuts[0].args[1] - cuts[1].args[1])),
                ref_gap=float(np.linalg.norm(cuts[0].args[3] - cuts[1].args[3])))


def run():
    start = process_time()
    sys.setrecursionlimit(6500)
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    from . import braking_credit as job, stroke_states as states, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    files = {Path(__file__), Path(study.__file__), ROOT/'trials.json.gz'}
    d = archive.read(ROOT/'trials.json.gz')
    assert all(archive.digest(k) == v for k, v in d['pins'].items())
    bank, _, _ = direct.training(files)
    with study.context(states.capture):
        other = {row[1]['card']['id']: row for row in states.capture.cases(0, files)}
    assert len(other) == 4
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    rows = {}
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for slot in range(4):
                for row in states.cases(slot, files):
                    uid = row[1]['card']['id']
                    if uid in other and row[3] == other[uid][3]:
                        pair = row, other.pop(uid)
                        rec = compare((long, sim, arena), job, hand, bank, direct.memory, pair)
                        print(uid, rec['q_gap'], [r['legal'] for r in rec['results']], flush=True)
                        rows[uid] = rec
    finally:
        arena.close()
        stock.close()
    assert not other
    pins = {str(p.resolve().relative_to(Path.cwd())): archive.digest(p) for p in files}
    with (ROOT/'exchange.json').open('x') as f:
        json.dump(dict(rows=rows, cpu=process_time()-start, pins=pins), f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    run()
