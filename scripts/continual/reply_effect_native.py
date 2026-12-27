"""CL1829. Change one contribution to the next return at a time, in the evaluator."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import reply_effect_pairs as sample
from .reply_effect_pairs import ROOT, REPORT, CUTS, KEYS, digest, pins, cpu, study

TRIALS = ROOT/'trials.json.gz'
HEIGHTS_MM = [0., -1., -.75, -.5, -.25, .25, .5, .75, 1.]
MODES = ('recorded', 'wait', 'remove', 'exchange', 'opposite')
H = 72


def predictions(own, other):
    """Transfer six signed errors relative to each later public estimate."""
    actual = np.array(own['choice']['f'])
    late = np.array(own['revision']['later'])
    other_f = np.array(other['choice']['f'])
    other_late = np.array(other['revision']['later'])
    return np.stack((actual, late, late+(other_f-other_late), other_f))


def after(actions, lead=0):
    assert lead >= 0 and len(actions)+lead <= H
    return np.pad(actions, ((lead, H-len(actions)-lead), (0, 0)))


def actions(bank, memory, limits, item, paired):
    i, j, name, cause, at, point, request = item
    lead = request['tick']-at
    ref = np.array(point['obs'][at][3])
    other_ref = np.array(paired[5]['obs'][paired[4]][3])
    fs = predictions(request, paired[-1])
    raw = np.asarray(point['actions'][at:at+H])[:, :5]
    tapes = [after(raw)]
    for k, f in enumerate(fs):
        origin = other_ref if k == 3 else ref
        tapes.append(after(memory.read(bank, f, origin, limits), lead))
    if not request['revision']['effort']['early']:
        n = min(request['recovery']-at if 'recovery' in request else H, len(raw), lead+46)
        np.testing.assert_array_equal(tapes[1][:n], raw[:n])
    return fs, np.stack(tapes)


def make(long, hand, s):
    args = np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0]
    return long.P.cache._Cut(s['state'], False, args)


def exchange(arena, own, other):
    """Retain the incoming ball at its actual phase on the other recovered body."""
    own.restore(arena)
    a = arena.data
    q0, v0 = arena._ball_joint, arena._ball_dof
    state = [a.qpos[q0:q0+7].copy(), a.qvel[v0:v0+6].copy(), a.qacc_warmstart[v0:v0+6].copy()]
    now = a.time
    other.restore(arena)
    a.qpos[q0:q0+7], a.qvel[v0:v0+6], a.qacc_warmstart[v0:v0+6] = state
    a.time = now
    return type(own).capture(arena, other.args)


def run():
    from . import braking_credit as job, intercept_memory_trials as direct, late_meeting_drive as replay
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    assert not TRIALS.exists() and H == replay.model.HORIZON
    checks = json.loads(REPORT.read_bytes())['pins']
    assert all(digest(k) == v for k, v in checks.items())
    modules = (job, job.fork, job.engine, job.engine.native, job.engine.native.advance,
               job.engine.access, replay, replay.model, direct, direct.memory, long, long.P.cache,
               long.C, long.C.B, long.C.L.F, long.P.E, t, t.A)
    files = {REPORT, CUTS, Path(__file__), long.C.L.F.CPP, *map(Path, checks)}
    files.update(Path(m.__file__) for m in modules)
    items = list(sample.pairs(files))
    with np.load(CUTS) as f:
        states = [dict(zip(f.files, entry, strict=True)) for entry in zip(*map(f.get, f.files), strict=True)]
    assert len(states) == len(items) == 18
    bank, _, _ = direct.training(files)
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for n, (s, item) in enumerate(zip(states, items, strict=True)):
                i, j, name, cause, at, point, request = item
                lead = request['tick']-at
                assert (s['i'], s['j'], s['role'], s['at']) == (i, j, name, at)
                assert name == KEYS[n % 2] and items[n^1][:2] == (i, j)
                fs, moves = actions(bank, direct.memory, hand.limits, item, items[n^1])
                assert abs(moves).max() <= .8
                original, other = (make(long, hand, state) for state in (s, states[n^1]))
                np.testing.assert_array_equal(exchange(arena, original, original).state, original.state)
                crossed = exchange(arena, original, other)
                played = point['placements']['delivered'][j]
                row = dict(i=i, j=j, role=name, cause=cause, lead=lead, forecasts=fs.tolist(),
                           early=request['revision']['effort']['early'], moves=moves.tolist(),
                           q_distance=float(np.linalg.norm(s['q']-states[n^1]['q'])),
                           ref_distance=float(np.linalg.norm(s['ref']-states[n^1]['ref'])))
                for body, cut in (('own', original), ('other', crossed)):
                    wins, hits = [], []
                    for dz in HEIGHTS_MM:
                        start = t.A.shifted(arena, cut, dz/1000) if dz else cut
                        out, q, steps = replay.proof(job, (long, sim, arena), start, moves)
                        wins.append(out['legal'].astype(bool).tolist())
                        hits.append((out['approach'][:, 18] == 1).tolist())
                        if body == 'own' and not dz:
                            assert wins[-1][0] == played['near_landed']
                            assert hits[-1][0] == (played['near_contact'] is not None)
                            stop = min(steps[0], len(point['obs'])-at)
                            if played['near_contact']:
                                stop = min(stop, played['near_contact']['step']-at)
                            assert stop > lead
                            recorded = np.asarray([r[2] for r in point['obs'][at:at+stop]])
                            difference = float(np.max(abs(q[0, :stop]-recorded)))
                            assert difference < 1e-10, (i, name, difference)
                            row.update(verified=stop, error=difference, steps=steps)
                    row[body] = dict(wins=wins, contacts=hits)
                rows.append(row)
                print(i, name, row['own']['wins'][0], round(cpu(), 2), flush=True)
    finally:
        arena.close()
        stock.close()
    study.save(TRIALS, dict(rows=rows, modes=MODES, heights=HEIGHTS_MM, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
