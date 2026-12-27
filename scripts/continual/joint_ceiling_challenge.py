"""CL1789. Native movement controls and causal credit for earlier reversals."""
import gzip
import json
import os
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np

from . import joint_ceiling_native as run
from . import joint_ceiling_score as score
from .joint_ceiling_native import ROOT, model, native

LOCKS = {
    ROOT/'CHALLENGE.md': '526d707acc705b747c80d5c4d8a2a83c392e9dd4749f978266f6ae065ad11e33',
    run.TRIALS: '8e12535a608e3be82047f0a991c92b110a4e85b830c69039ea100de98814ab1d',
    score.RESULTS: '0fc47a58514c8825e2031c4e4c9f3a075a29587b520e2c89ef104847898df19f',
}
PARTS = {'early': ROOT/'early.json.gz', 'cue': ROOT/'cue.json.gz'}
LEARNERS = ('active', 'erase', 'wrong', 'freeze')
ROLES = ('ordinary', 'fixed', 'clip', 'after', *LEARNERS)


def history(saved=None):
    if saved is None:
        return {k: np.zeros(5, bool) for k in LEARNERS}
    return {k: np.array(saved[k], bool) for k in LEARNERS}


def rapid(angles):
    rounded = np.rint(np.asarray(angles)/model.COUNT)*model.COUNT
    return score.motion(np.diff(rounded, axis=0))['rapid'] > 0


def learn(memory, ids, outcomes, cue):
    for name in LEARNERS:
        if cue and name == 'freeze':
            continue
        index = ids[ROLES.index(name)]
        memory[name] |= rapid(outcomes[index]['q'])


def rates(intent, memory, first, horizon):
    if first:
        memory['erase'].fill(False)
    before, initial, clock, later = intent
    ordinary = np.vstack((before, initial if later is None else later[0]))
    fixed = model.movement(before, initial, clock, np.full(5, .4), later)
    clipped = ordinary.copy()
    lead = len(before)
    clipped[lead:] = np.clip(ordinary[lead:], -(.4+.03), .4+.03)
    end = clock if later is None else max(4, later[1])
    assert clock >= 4
    after = ordinary.copy()
    after[lead+end:] = clipped[lead+end:]
    batch = [ordinary, fixed, clipped, after]
    for name in LEARNERS:
        mask = np.roll(memory[name], 2) if name == 'wrong' else memory[name]
        batch.append(np.where(mask, fixed, ordinary))
    moves, ids = [], []
    for u in batch:
        assert np.max(abs(u)) <= .8
        tape = np.pad(u, ((0, horizon-len(u)), (0, 0)))
        index = next((i for i, a in enumerate(moves) if a.tobytes() == tape.tobytes()), None)
        if index is None:
            index = len(moves)
            moves.append(tape)
        ids.append(index)
    return np.stack(moves), ids


def cues(study, files):
    cases = []
    for slot in range(4):
        path = study.ROOT/f'case-{slot}.json.gz'
        archive = score.read(path)
        files.add(path)
        assert all(native.digest(k) == v for k, v in archive['pins'].items())
        files.update(map(Path, archive['pins']))
        for case, row in zip(study.cuts.cases(slot, files), archive['rows'], strict=True):
            assert (case[1]['card']['id'], case[3]) == (row['id'], row['leg'])
            cases.append((510, case, row))
    assert len(cases) == 93
    yield from sorted(cases, key=lambda c: (c[2]['game'], c[2]['leg']))


def led(source, states, files):
    prior = score.read(native.SOURCE)['rows']
    for (panel, case), row in zip(source.cases(files, states), prior, strict=True):
        assert panel == row['panel']
        yield panel, case, row


def experiment(panel, case, old, ctx, memory):
    s, point, tick, leg, request, obs = case
    job, t, drive, env, hand, direct, bank, pace, training = ctx
    long, sim, arena = env
    game = int(s['index'][0])
    assert not s['received'] and not s['latch']
    assert (game, point['card']['id'], leg) == (old['game'], old['id'], old['leg'])
    ref, f = np.asarray(obs['ref'][:5]), np.array(request['choice']['f'])
    cue = panel == 510
    if cue:
        code = pace.target.baseline(bank, f)
        clock = 60*f[2]
        tail = direct.memory.decode(code, clock, ref, hand.limits)
        assert direct.stamp(tail) == old['integrated']['stamp']
        intent = np.empty((0, 5)), tail, round(max(7., clock+code[10])), None
        baseline = old['integrated']
        hit = baseline['contact']
        wins = baseline['wins'][:3]
        assert direct.teacher.CHECKS[:3] == (0., -.001, .001)
    else:
        lead = request['tick']-tick
        speed = pace.intent(training, np.array(obs['x']), 'full')
        intent = model.intent(bank, lead, speed, ref, f, request['revision'], hand.limits)
        hit, wins = old['hit'][2], [w[2] for w in old['wins']]
    batch, ids = rates(intent, memory, leg == int(not cue), 46 if cue else 72)
    cut = long.P.cache._Cut(s['state'], False,
        (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0]))
    outcomes = native.grade(job, env, t, drive, cut, batch, True)
    stock = outcomes[0]
    assert stock['hit'] == hit and stock['legal'] == wins[0]
    if stock['legal']:
        assert stock['shifts'] == wins[1:]
    if not cue:
        n = old['steps'][2]
        np.testing.assert_array_equal(batch[0, :n], old['rates'][2][:n])
        np.testing.assert_array_equal(stock['q'], old['q'][2][:n])
    learn(memory, ids, outcomes, cue)
    before, initial, clock, later = intent
    return dict(panel=panel, game=game, id=old['id'], leg=leg, lead=len(before),
                initial=initial.tolist(), before=before.tolist(), clock=clock,
                final=later[0].tolist() if later else None, next_clock=later[1] if later else None,
                commands=list(map(native.digest_array, batch)), ids=ids, outcomes=outcomes)


def main(mode):
    out = PARTS[mode]
    if out.exists():
        raise FileExistsError(out)
    assert all(native.digest(p) == v for p, v in LOCKS.items())
    prior = score.read(run.TRIALS)
    assert all(native.digest(p) == v for p, v in prior['pins'].items())
    files = {*LOCKS, Path(__file__), Path(score.__file__), *map(Path, prior['pins'])}
    cue = mode == 'cue'
    prev = None
    if cue:
        files.add(PARTS['early'])
        prev = score.read(PARTS['early'])
        assert len(prev['rows']) == 228 and all(native.digest(p) == v for p, v in prev['pins'].items())
    memory = history(prev['memory'] if cue else None)
    from . import split_pace_native as source, first_states as states, late_meeting_drive as drive
    from . import braking_credit as job, intercept_memory_trials as direct, split_pace as pace
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    bank, excluded, _ = direct.training(files)
    training, seen = pace.practice(bank, direct.load(native.PRACTICE, files)['games'])
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    ctx = (job, t, drive, (long, sim, arena), hand, direct, bank, pace, training)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena), \
                patch.object(drive.model, 'HORIZON', 46 if cue else 72):
            cases = cues(direct, files) if cue else led(source, states, files)
            for panel, case, old in cases:
                if process_time()+(prev['cpu'] if cue else 0) > 344:
                    break
                assert old['id'] not in excluded
                if cue:
                    direct.engine.access.relocate(arena, case[0], hand, long, np.zeros(3))
                    assert not guard.violations(arena.data, update=False)
                    with direct.engine.native.source.surface(arena, sim, direct.engine.LEVELS['regular']):
                        row = experiment(panel, case, old, ctx, memory)
                else:
                    assert old['id'] not in seen
                    row = experiment(panel, case, old, ctx, memory)
                rows.append(row)
                if len(rows) in (1, 93, 228) or not len(rows) % 40:
                    print(len(rows), round(process_time(), 2),
                          np.sum([[r['outcomes'][i]['legal'] for i in r['ids']] for r in rows], axis=0),
                          flush=True)
    finally:
        stock.close()
        arena.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): native.digest(p) for p in sorted(files)}
    obj = dict(rows=rows, roles=ROLES, limits=hand.limits.tolist(), cpu=process_time(), pins=pins,
               memory={k: x.tolist() for k, x in memory.items()})
    raw = json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()
    with out.open('xb') as stream:
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print(len(rows), process_time(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main(sys.argv[1])
