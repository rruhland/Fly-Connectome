"""CL1769 follow-up. Test learning across approaches with the same raw travel signal."""
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import broad_table_native as job
from .broad_table_native import policy, ROOT

ROLES = ('raw', 'prefix', 'reset', 'previous', 'pooled', 'rotate', 'mono',
         'inverse', 'frozen', 'one', 'two', 'exact')
LOCKS = {
    ROOT/'CHALLENGE.md': '027c5e6cc6a9ea1b7ba1a1e0b5b56aebf20eb798a6e6ec8bbc2d47062f0b11ec',
    job.TRIALS: '9c68c83e35484bae8ba428371b470418c6165ec606779624679f30a27bc28e27',
    ROOT/'results.json': '3ac51e199f064542add36042b41cf92fb4e8a09e3e6280825cac5eadc12f4c88',
}
OUT = ROOT/'challenge.json.gz'


def schedule(mode, panel, game):
    if mode == 'original':
        return job.schedule(panel, game)
    if mode != 'alternating':
        raise ValueError(mode)
    block = game//6
    if (block % 2 == 0) == (panel == 914):
        return 'A', np.array([2, 0, 3, 1, 0])
    return 'B', np.array([0, 3, 0, 1, 2])


def diagonal(examples):
    x = np.vstack([policy.features(q) for q, _ in examples])
    y = np.vstack([ref[1:]-ref[0] for _, ref in examples])
    fit = np.zeros((15, 5))
    for axis in range(5):
        a = x[:, axis::5]
        fit[axis::5, axis] = np.linalg.solve(a.T@a+1.e-4*np.eye(3), a.T@y[:, axis])
    return fit, x, y


def observers(inverse, mono):
    eye = np.eye(15, 5)
    models = dict(inverse=inverse, mono=mono)
    return [policy.Observer(models.get(role, eye), 'carry' if role in models else role)
            for role in ROLES[:-1]]


def assigned(readers, leg, base, lead, before, limits):
    if leg == 1:
        for observer in readers:
            observer.begin()
    count = min(lead, policy.MAX_READS)
    q = np.array(base['q'][:count+1])
    du = before[:count]*limits[0, :5]
    assert len(q) == count+1
    return [reader.choose(q, du).tolist() for reader in readers]


def trial(ctx, data, old, group, readers):
    jobenv, t, drive, env, hand, bank, history = ctx
    panel, (s, p, tick, leg, request, h) = data
    assert not s['received'] and not s['latch']
    assert p['card']['id'] == old['id'] and panel == old['panel'] and leg == old['leg']
    assert int(s['index'][0]) == old['game']
    phase, delay = schedule(group, panel, old['game'])
    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
    cut = env[0].P.cache._Cut(s['state'], False, args)
    lead = request['tick']-tick
    assert lead == old['lead']
    ordinary = np.array(old['outcomes'][old['ids'][job.ROLES.index('frozen')]]['u'])
    before = ordinary[:lead]
    if group == 'original':
        assert np.array_equal(delay, old['delay'])
        base = old['outcomes'][0]
        available = {tuple(a['ages']): a for a in old['outcomes']}
    else:
        # Get the measured common prefix. Do not reveal any later read or grade.
        base, = job.grade(jobenv, env, t, drive, cut, job.deliver(ordinary, delay)[None], False)
        available = {}
    selected = assigned(readers, leg, base, lead, before, hand.limits)+[delay.tolist()]
    if group == 'original':
        for ii, role in [(0, 'raw'), (7, 'carry')]:
            assert selected[ii] == old['outcomes'][old['ids'][job.ROLES.index(role)]]['ages']
    ref = np.array(h['ref'][:5])
    rate = np.array(ordinary[:lead])
    # CL1609 onset uses the same frozen rate as on the archived primary trial.
    speed = job.policy.joint_pace.vision.predict(history,
             np.array(h['x'])/job.policy.joint_pace.vision.SCALE)
    replay, at, last = policy.joint_pace.begin(speed, lead, ref, hand.limits)
    np.testing.assert_array_equal(rate, replay)
    unique = list(dict.fromkeys(map(tuple, selected)))
    ids = [unique.index(tuple(a)) for a in selected]
    rates = [job.pad(before, policy.ending(bank, np.array(request['choice']['f']), ref, at, last,
                                          hand.limits, np.array(a), request['revision'])) for a in unique]
    np.testing.assert_array_equal(rates[ids[ROLES.index('frozen')]], ordinary)
    delivered = np.array([job.deliver(u, delay) for u in rates])
    new = [i for i, age in enumerate(unique) if age not in available]
    if new:
        graded = job.grade(jobenv, env, t, drive, cut, delivered[new], True)
        for i, item in zip(new, graded, strict=True):
            item.update(u=rates[i].tolist(), ages=list(unique[i]), delivered=job.digest_array(delivered[i]))
            available[unique[i]] = item
    outcomes = [available[k] for k in unique]
    for i, a in enumerate(outcomes):
        assert a['u'] == rates[i].tolist() and a['delivered'] == job.digest_array(delivered[i])
        assert a['q'][:lead+1] == base['q'][:lead+1]
    if group != 'original':
        frozen = outcomes[ids[ROLES.index('frozen')]]
        assert all(frozen[k] == base[k] for k in ('q', 'hit', 'legal'))
    return dict(group=group, panel=panel, id=old['id'], game=old['game'], leg=leg, lead=lead,
                phase=phase, delay=delay.tolist(), outcomes=outcomes, ids=ids, new=new)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    assert all(job.digest(p) == digest for p, digest in LOCKS.items())
    with gzip.open(job.TRIALS) as f:
        previous = json.load(f)
    assert all(job.digest(p) == digest for p, digest in previous['pins'].items())
    from . import split_pace_native as source, first_states as states, late_meeting_drive as drive
    from . import braking_credit as engine, intercept_memory_trials as direct, split_pace as pace
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    files = {*LOCKS, Path(__file__), *map(Path, previous['pins'])}
    bank, excluded, _ = direct.training(files)
    games = direct.load(job.PRACTICE, files)['games']
    ctx_history, ids = pace.practice(bank, games)
    assert len(ids) == 24 and len(ctx_history) == 159
    inverse = np.array(previous['weights'])
    mono, _, _ = diagonal(list(job.practice(games)))
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = engine.engine.access.setup(t, core, np.zeros(3))
    ctx = (engine, t, drive, (long, sim, arena), hand, bank, ctx_history)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for mode in ('original', 'alternating'):
                readers = observers(inverse, mono)
                for data, old in zip(source.cases(files, states), previous['rows'], strict=True):
                    if process_time() > 370:
                        break
                    assert old['id'] not in excluded | ids
                    row = trial(ctx, data, old, mode, readers)
                    rows.append(row)
                    if len(rows) in (1, 228, 456) or len(rows) % 40 == 0:
                        print(mode, len(rows), round(process_time(), 2),
                              np.sum([[r['outcomes'][k]['legal'] for k in r['ids']] for r in rows
                                      if r['group'] == mode], axis=0), flush=True)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): job.digest(p) for p in sorted(files)}
    obj = dict(rows=rows, roles=ROLES, pins=pins, mono=mono.tolist(), cpu=process_time())
    with OUT.open('xb') as stream:
        raw = json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print(len(rows), process_time(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
