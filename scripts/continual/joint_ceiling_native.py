"""CL1789. Matched native reissue with a changed rate interface."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time, perf_counter_ns

import numpy as np

from . import joint_ceiling as model
from . import broad_table_native as native

ROOT = model.ROOT
ROLES = model.ROLES + ('exact', 'unrestricted')
TRIALS = ROOT/'trials.json.gz'
ORD = ROLES.index('ordinary')


def schedule(panel, game):
    if panel not in (914, 1102) or not 0 <= game < 24:
        raise ValueError((panel, game))
    if game < 6 or game >= 18:
        return 'first' if game < 6 else 'restored', np.full(5, .8)
    return 'changed', np.array([.405, .8, .8, .8, .335] if panel == 914
                               else [.8, .235, .8, .365, .8])


def plan(intent, memories, first, cap):
    before, initial, clock, later = intent
    selected = {m.role: m.start(first) for m in memories}
    selected.update(exact=cap, unrestricted=np.full(5, .8))
    assert tuple(selected) == ROLES
    issued, delivered, indices = [], [], []
    for name, ceiling in selected.items():
        tic = perf_counter_ns()
        u = model.movement(before, initial, clock, ceiling, later, name == 'strict')
        if name == 'carry':
            us = (perf_counter_ns()-tic)/1.e3
        padded = native.pad(u[:len(before)], u[len(before):])
        received = padded if name == 'unrestricted' else np.clip(padded, -cap, cap)
        idx = next((i for i, a in enumerate(delivered) if a.tobytes() == received.tobytes()), None)
        if idx is None:
            idx = len(delivered)
            delivered.append(received)
        issued.append(padded)
        indices.append(idx)
    return np.asarray(list(selected.values())), issued, delivered, indices, us


def update(memories, indices, outcomes, issued, ref, limits):
    valid = {}
    for i, memory in enumerate(memories):
        tic = perf_counter_ns()
        q = outcomes[indices[i]]['q']
        valid[memory.role] = memory.observe(ref, issued[i], q, limits)
        if memory.role == 'carry':
            us = (perf_counter_ns()-tic)/1.e3
    return valid, us


def experiment(data, prev, memories, bank, training, limits, env, job, t, drive, pace, long):
    panel, (s, point, tick, leg, request, public) = data
    game = int(s['index'][0])
    assert not s['received'] and not s['latch'] and leg
    assert (game, point['card']['id'], leg, panel) == tuple(prev[k] for k in ('game', 'id', 'leg', 'panel'))
    phase, cap = schedule(panel, game)
    lead = request['tick']-tick
    assert 1 <= lead == prev['lead'] <= 26
    ref = np.array(public['ref'][:5])
    speed = pace.intent(training, np.array(public['x']), 'full')
    np.testing.assert_array_equal(speed, prev['prediction'][2])
    f = np.array(request['choice']['f'])
    rev = request['revision']
    intent = model.intent(bank, lead, speed, ref, f, rev, limits)
    selected, issued, sent, ids, us = plan(intent, memories, leg == 1, cap)
    args = (np.zeros_like(env[3].actor.gain), s['q'], s['prev'], s['ref'], limits[0])
    cut = long.P.cache._Cut(s['state'], False, args)
    results = native.grade(job, env[:3], t, drive, cut, np.stack(sent), True)
    stock = results[ids[-1]]
    assert stock['hit'] == prev['hit'][2] and stock['legal'] == prev['wins'][0][2]
    if stock['legal']:
        assert stock['shifts'] == [w[2] for w in prev['wins'][1:]]
    steps = prev['steps'][2]
    assert len(stock['q']) == steps
    np.testing.assert_array_equal(stock['q'], prev['q'][2][:steps])
    np.testing.assert_array_equal(issued[ORD], issued[-1])
    np.testing.assert_array_equal(issued[-1][:steps], prev['rates'][2][:steps])
    for idx in ids[:-1]:
        assert results[idx]['q'][:lead+1] == results[ids[ORD]]['q'][:lead+1]
        assert results[idx]['hit'] or not results[idx]['legal']
    valid, obs_us = update(memories, ids, results, issued, ref, limits)
    before, initial, clock, later = intent
    return dict(panel=panel, game=game, id=prev['id'], leg=leg, lead=lead, phase=phase, cap=cap.tolist(),
                initial=initial.tolist(), clock=clock, revised=bool(later),
                next_clock=later[1] if later else None, final=later[0].tolist() if later else None,
                selected=selected.tolist(), valid=valid, ids=ids, outcomes=results,
                commands=list(map(native.digest_array, issued)), delivered=list(map(native.digest_array, sent)),
                us=[us, obs_us])


def main():
    if TRIALS.exists():
        raise FileExistsError(TRIALS)
    locks = {p: v for p, v in native.LOCKS.items() if p in (native.SOURCE, native.PRACTICE)}
    locks[ROOT/'PROTOCOL.md'] = model.LOCK
    assert all(native.digest(p) == v for p, v in locks.items())
    with gzip.open(native.SOURCE) as f:
        archive = json.load(f)
    assert all(native.digest(p) == v for p, v in archive['pins'].items())
    from . import split_pace_native as source, first_states as states, late_meeting_drive as drive
    from . import braking_credit as job, intercept_memory_trials as direct, split_pace as pace
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    modules = (native, native.policy, model, drive, source, states, job, job.fork, job.engine,
               job.engine.access, direct, pace, pace.pace, pace.target, long, t, t.A)
    files = {Path(__file__), *locks, *map(Path, archive['pins']), long.C.L.F.CPP,
             *[Path(m.__file__) for m in modules]}
    bank, excluded, _ = direct.training(files)
    games = direct.load(native.PRACTICE, files)['games']
    training, prior = pace.practice(bank, games)
    assert len(training) == 159 and len(prior) == 24
    memories = [model.Memory(role) for role in model.ROLES]
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena, hand
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for data, prev in zip(source.cases(files, states), archive['rows'], strict=True):
                if process_time() > 455:
                    break
                assert prev['id'] not in excluded | prior
                rows.append(experiment(data, prev, memories, bank, training, hand.limits, env,
                                       job, t, drive, pace, long))
                if len(rows) in (1, 113, 228) or not len(rows) % 20:
                    totals = np.sum([[r['outcomes'][j]['legal'] for j in r['ids']] for r in rows], axis=0)
                    print(len(rows), round(process_time(), 2), totals, flush=True)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): native.digest(p) for p in sorted(files)}
    obj = dict(rows=rows, roles=ROLES, pins=pins, limits=hand.limits.tolist(), cpu=process_time())
    raw = json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()
    with TRIALS.open('xb') as stream:
        stream.write(gzip.compress(raw, mtime=0, compresslevel=4))
    print(len(rows), process_time(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
