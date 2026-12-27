"""CL1769. Native follow-up grading with a FIFO on each issued rate channel."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import process_time, perf_counter_ns

import numpy as np

from . import broad_table as policy

ROOT = policy.ROOT
SOURCE = ROOT.parent/'cl1609_split_pace/trials.json.gz'
PRACTICE = ROOT.parent/'cl909_intercept_games/carry/live-3.json.gz'
LOCKS = {
    SOURCE: 'a61341c71c3e5d907029d01b38ed94b375276fea48d3d5ec764a7df7262c3a2f',
    PRACTICE: '6f9a2f1e228a675489a8a7e4cef39c375df269099e0f7f0106107d296ff064e9',
    ROOT/'PROTOCOL.md': policy.LOCK,
}
TRIALS = ROOT/'trials.json.gz'
ROLES = (*policy.ROLES, 'exact')
HORIZON = 72


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def practice(games):
    for game in games:
        point, = game['points']
        for request in game['requests']:
            start = request['tick']
            obs = point['obs'][start:start+policy.MAX_READS+1]
            if len(obs) > 1:
                yield np.asarray([v[2] for v in obs]), np.asarray([v[3] for v in obs])


def schedule(panel, game):
    if not 0 <= game < 24:
        raise ValueError(game)
    phase = 'first' if game < 6 else 'changed' if game < 18 else 'restored'
    changed = {914: [3, 0, 2, 1, 0], 1102: [0, 2, 1, 0, 3]}
    return phase, np.asarray(changed[panel] if phase == 'changed' else [0]*5)


def deliver(issued, delay):
    if len(delay) != 5 or np.any(delay < 0) or np.any(delay >= len(issued)):
        raise ValueError('Invalid rate delay')
    out = np.zeros_like(issued)
    for axis, age in enumerate(delay):
        out[age:, axis] = issued[:len(issued)-age, axis]
    return out


def pad(before, tail):
    rates = np.vstack((before, tail))
    assert np.max(abs(rates)) <= .8
    return np.pad(rates, ((0, HORIZON-len(rates)), (0, 0)))


def grade(job, env, t, drive, cut, batch, proof):
    score, q, steps = drive.proof(job, env, cut, batch)
    legal = score['legal'].astype(bool)
    contacts = score['approach'][:, 18] == 1
    winners = np.flatnonzero(legal)
    checks = [[None, None] for _ in batch]
    if proof and len(winners):
        for j, dz in enumerate((-.001, .001)):
            state = t.A.shifted(env[2], cut, dz)
            out, _, _ = drive.proof(job, env, state, batch[winners])
            for k, i in enumerate(winners):
                checks[i][j] = bool(out['legal'][k])
    return [dict(legal=bool(legal[i]), hit=bool(contacts[i]), shifts=checks[i],
                 q=q[i, :n].tolist()) for i, n in enumerate(steps)]


def experiment(data, prev, training, observers, bank, limits, env, job, t, drive, pace, long):
    panel, (s, p, tick, leg, request, h) = data
    game = int(s['index'][0])
    assert not s['received'] and not s['latch'] and leg
    assert (game, p['card']['id'], leg, panel) == tuple(prev[k] for k in ('game', 'id', 'leg', 'panel'))
    if leg == 1:
        for reader in observers:
            reader.begin()
    phase, delay = schedule(panel, game)
    lead = request['tick']-tick
    assert lead == prev['lead'] and 1 <= lead <= 26
    ref = np.array(h['ref'][:5])
    speed = pace.intent(training, np.array(h['x']), 'full')
    np.testing.assert_array_equal(speed, prev['prediction'][2])
    before, at, last = pace.pace.begin(speed, lead, ref, limits)
    f = np.array(request['choice']['f'])
    revision = request['revision']
    ordinary = pad(before, pace.finish(bank, f, ref, at, last, limits, revision, 'full'))
    args = (np.zeros_like(env[3].actor.gain), s['q'], s['prev'], s['ref'], limits[0])
    cut = long.P.cache._Cut(s['state'], False, args)
    initial = np.stack([ordinary, deliver(ordinary, delay)]) if delay.any() else ordinary[None]
    base = grade(job, env[:3], t, drive, cut, initial, False)
    assert base[0]['hit'] == prev['hit'][2] and base[0]['legal'] == prev['wins'][0][2]
    steps = prev['steps'][2]
    assert len(base[0]['q']) == steps
    np.testing.assert_array_equal(base[0]['q'], prev['q'][2][:steps])
    np.testing.assert_array_equal(ordinary[:steps], prev['rates'][2][:steps])
    # Only the shared, already observed preparation may affect the timing decision.
    n = min(lead, policy.MAX_READS)
    q = np.asarray(base[-1]['q'][:n+1])
    assert len(q) == n+1
    increments = before[:n]*limits[0, :5]
    tic = perf_counter_ns()
    first = observers[0].choose(q, increments)
    carry = policy.ending(bank, f, ref, at, last, limits, first, revision)
    ms = (perf_counter_ns()-tic)/1e6
    choices = [first, *(m.choose(q, increments) for m in observers[1:]), delay]
    unique, ids = [], []
    for age in choices:
        if age.tolist() not in unique:
            unique.append(age.tolist())
        ids.append(unique.index(age.tolist()))
    tails = [carry]+[policy.ending(bank, f, ref, at, last, limits, np.array(age), revision)
                     for age in unique[1:]]
    issued = np.array([pad(before, tail) for tail in tails])
    np.testing.assert_array_equal(issued[ids[ROLES.index('frozen')]], ordinary)
    sent = np.stack([deliver(a, delay) for a in issued])
    results = grade(job, env[:3], t, drive, cut, sent, True)
    frozen = results[ids[ROLES.index('frozen')]]
    assert all(frozen[k] == base[-1][k] for k in ('q', 'legal', 'hit'))
    if not delay.any() and frozen['legal']:
        assert frozen['shifts'] == [w[2] for w in prev['wins'][1:]]
    for i, item in enumerate(results):
        assert item['q'][:lead+1] == base[-1]['q'][:lead+1]
        assert item['hit'] or not item['legal']
        item.update(ages=unique[i], u=issued[i].tolist(), delivered=digest_array(sent[i]))
    return dict(panel=panel, game=game, id=prev['id'], leg=leg, lead=lead, phase=phase,
                ms=ms, delay=delay.tolist(), ids=ids, forecast=f.tolist(), outcomes=results,
                belief=observers[0].prob.tolist(), stock_steps=steps)


def digest_array(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    if TRIALS.exists():
        raise FileExistsError(TRIALS)
    assert all(digest(p) == v for p, v in LOCKS.items())
    with gzip.open(SOURCE) as f:
        archive = json.load(f)
    assert all(digest(p) == v for p, v in archive['pins'].items())
    from . import split_pace_native as source, first_states as states, late_meeting_drive as drive
    from . import braking_credit as job, intercept_memory_trials as direct, split_pace as pace
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    modules = (policy, policy.intercept_memory, policy.joint_pace, drive, source, states, job,
               job.fork, job.engine, job.engine.access, direct, pace, long, t, t.A)
    files = {Path(__file__), *LOCKS, *map(Path, archive['pins']), long.C.L.F.CPP,
             *[Path(m.__file__) for m in modules]}
    bank, excluded, _ = direct.training(files)
    games = direct.load(PRACTICE, files)['games']
    training, prior = pace.practice(bank, games)
    assert len(training) == 159 and len(prior) == 24
    inverse, n = policy.fit(practice(games))
    observers = [policy.Observer(inverse, role) for role in policy.ROLES]
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena, hand
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for data, prev in zip(source.cases(files, states), archive['rows'], strict=True):
                if process_time() > 490:
                    break
                assert prev['id'] not in excluded | prior
                row = experiment(data, prev, training, observers, bank, hand.limits, env,
                                 job, t, drive, pace, long)
                rows.append(row)
                if len(rows) in (1, 113, 228) or not len(rows) % 20:
                    counts = np.sum([[r['outcomes'][j]['legal'] for j in r['ids']] for r in rows], axis=0)
                    print(len(rows), round(process_time(), 2), counts, flush=True)
    finally:
        arena.close()
        stock.close()
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in sorted(files)}
    obj = dict(rows=rows, roles=ROLES, pins=pins, limits=hand.limits.tolist(),
               weights=inverse.tolist(), samples=n, cpu=process_time())
    raw = json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()
    with TRIALS.open('xb') as stream:
        stream.write(gzip.compress(raw, mtime=0, compresslevel=4))
    print(len(rows), process_time(), flush=True)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
