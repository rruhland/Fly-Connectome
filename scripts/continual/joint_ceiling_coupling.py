"""CL1789. Cross wrist flex and other rates with no change to the native plant."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import joint_ceiling_check as check
from .joint_ceiling_check import ROOT, model, native, score, trial

LOCKS = {
    ROOT/'COUPLING.md': '5b5c9834fc2cc836393b16df6decec636f3a66c75fd889284de31a260a2e7f0b',
    trial.PARTS['early']: '8d13b86c08d3a5c03c9df17f7ee3220b3e2941ad955e933493c062d413ffaebe',
    trial.PARTS['cue']: '5c9d7c570701653910bff66daeddef02bda900dc7eee57e911279d62697c76d5',
    check.OUT: '66045f40adda0db84e68e6808e58aa79e8de84e304197677b7686ad6229eddbf',
}
PARTS = {k: ROOT/f'coupling-{k}.json.gz' for k in trial.PARTS}
ROLES = ('ordinary', 'fixed', 'flex', 'other')


def cross(r):
    before = np.asarray(r['before']).reshape(-1, 5)
    initial = np.array(r['initial'])
    later = (np.array(r['final']), r['next_clock']) if r['final'] is not None else None
    intent = before, initial, r['clock'], later
    u, ids = trial.rates(intent, trial.history(), False, 46 if r['panel'] == 510 else 72)
    a, b, _, c = u[ids[:4]]
    for i, m in ((0, a), (1, b), (3, c)):
        assert native.digest_array(m) == r['commands'][r['ids'][i]]
    flex = np.arange(5) == 3
    batch = [a, b, np.where(flex, b, a), np.where(flex, a, b)]
    delta = np.flatnonzero(np.any(c != a, axis=1))
    return batch, (int(delta[0]) if len(delta) else None)


def grade(r, ctx, state):
    job, drive, env, t, hand = ctx
    args = (np.zeros_like(hand.actor.gain), state['q'], state['prev'], state['ref'], hand.limits[0])
    cut = env[0].P.cache._Cut(state['state'], False, args)
    batch, after = cross(r)
    unique, ids = [], []
    for tape in batch:
        idx = next((i for i, v in enumerate(unique) if v.tobytes() == tape.tobytes()), None)
        if idx is None:
            idx = len(unique)
            unique.append(tape)
        ids.append(idx)
    rates = np.stack(unique)
    out, q, n = drive.proof(job, env, cut, rates)
    outcomes = []
    new = []
    for i, u in enumerate(unique):
        hit = bool(out['approach'][i, 18] == 1)
        legal = bool(out['legal'][i])
        assert hit or not legal
        angles = q[i, :n[i]].tolist()
        if i in ids[:2]:
            base = r['outcomes'][r['ids'][ids.index(i)]]
            assert base['hit'] == hit and base['legal'] == legal and base['q'] == angles
            shifts = base['shifts']
        else:
            shifts = [None, None]
            if legal:
                new.append(i)
        outcomes.append(dict(q=angles, command=native.digest_array(u), hit=hit, legal=legal,
                             shifts=shifts, touch=float(out['approach'][i, 0])*60 if hit else None))
    if new:
        for j, z in enumerate((-.001, .001)):
            shifted = t.A.shifted(env[2], cut, z)
            test, _, _ = drive.proof(job, env, shifted, rates[new])
            for ix, k in enumerate(new):
                outcomes[k]['shifts'][j] = bool(test['legal'][ix])
    return dict(id=r['id'], leg=r['leg'], panel=r['panel'], after=after, ids=ids,
                outcomes=outcomes, shifted=2*len(new))


def main(mode):
    target = PARTS[mode]
    if target.exists():
        raise FileExistsError(target)
    assert all(native.digest(k) == v for k, v in LOCKS.items())
    data = score.read(trial.PARTS[mode])
    assert all(native.digest(k) == v for k, v in data['pins'].items())
    files = {*LOCKS, Path(__file__), Path(check.__file__), *map(Path, data['pins'])}
    cue = mode == 'cue'
    prior = score.read(PARTS['early'])['cpu'] if cue else 0.
    from . import split_pace_native as source, first_states as states, late_meeting_drive as drive
    from . import braking_credit as job, intercept_memory_trials as direct
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    ctx = job, drive, (long, sim, arena), t, hand
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena), \
                patch.object(drive.model, 'HORIZON', 46 if cue else 72):
            cases = trial.cues(direct, files) if cue else trial.led(source, states, files)
            for (panel, case, old), record in zip(cases, data['rows'], strict=True):
                if process_time()+prior > 265:
                    break
                assert (panel, old['id'], old['leg']) == (record['panel'], record['id'], record['leg'])
                if cue:
                    direct.engine.access.relocate(arena, case[0], hand, long, np.zeros(3))
                    assert not guard.violations(arena.data, update=False)
                    with direct.engine.native.source.surface(arena, sim, direct.engine.LEVELS['regular']):
                        row = grade(record, ctx, case[0])
                else:
                    row = grade(record, ctx, case[0])
                rows.append(row)
                if len(rows) in (1, 93, 228) or not len(rows) % 50:
                    print(len(rows), round(process_time(), 2),
                          np.sum([[r['outcomes'][i]['legal'] for i in r['ids']] for r in rows], axis=0),
                          flush=True)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): native.digest(p) for p in sorted(files)}
    bundle = dict(rows=rows, pins=pins, cpu=process_time(), roles=ROLES)
    with target.open('xb') as f:
        raw = json.dumps(bundle, separators=(',', ':'), allow_nan=False).encode()
        f.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print(len(rows), process_time(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main(sys.argv[1])
