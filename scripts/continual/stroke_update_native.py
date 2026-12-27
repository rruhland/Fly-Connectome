"""CL1859. Reissue public proposals on CL1852's saved native evaluation states."""
import os
from pathlib import Path
import sys

import numpy as np

from . import rally_carry_resolution as archive
from . import rally_reuse_screen as data
from . import stroke_update as policy
from .rally_carry_resolution import cpu, digest, pins, read, motor, encoder, trial

ROOT = Path('artifacts/cl1859_stroke_update')
PLAN = ROOT/'PROTOCOL.md'
TRIALS = ROOT/'trials.json.gz'
RESULT = ROOT/'results.json'
LOCK = '06f3e39da92e4d145fc575358b2eba28a7587b1c463158043463d76788f2e52a'
SHIFT = ROOT.parent/'cl159_signed_gap/observations.npz'


def order(item):
    panel, i, _ = item[0]['key'].split('-')
    return int(panel), int(i), item[0]['j']


def inputs(files):
    assert digest(PLAN) == LOCK and digest(data.PRACTICE) == data.LOCKS[data.PRACTICE]
    files.update({PLAN, data.PRACTICE, SHIFT, Path(__file__)})
    files.update(Path(m.__file__) for m in (archive, policy, data, motor, encoder, encoder.sensor,
                                            policy.blade, policy.blade.tracking,
                                            policy.blade.tracking.flight, policy.blade.arrival_clock))
    short, long = archive.inputs(files)
    cases = sorted(short+long, key=order)
    assert (len(short), len(long)) == (5, 60)
    assert len(set(map(order, cases))) == len(cases)
    games = read(data.PRACTICE)['games']
    prior_ids = {p['card']['id'] for g in games for p in g['points']}
    assert prior_ids.isdisjoint(c[2]['card']['id'] for c in cases)
    with np.load(SHIFT) as z:
        shift = z['shift']
    return cases, games, shift


def window(p, tick, req):
    n = min(46, len(p['obs'])-tick, req.get('recovery', req['tick']+46)-req['tick'])
    return p['obs'][tick:tick+n]


def practice(games, bank, limits, arm, shift):
    prior = policy.Error()
    eligible = 0
    for g in games:
        p, = g['points']
        for req in g['requests'][1:]:
            if req['revision']['length'] <= 4:
                continue
            assert not req['revision']['changed']
            eligible += 1
            at = req['tick']
            f = np.asarray(req['choice']['f'])
            ref = np.asarray(p['obs'][at][3][:5])
            base = motor.read(bank, f, ref, limits)
            obs = window(p, at, req)
            np.testing.assert_array_equal(base[:len(obs)], np.array(p['actions'][at:at+len(obs)])[:, :5])
            ctx = policy.context(f, base, ref, limits, arm, shift)
            if ctx is not None:
                prior.learn(ctx[-1], policy.discrepancy(ctx, obs, arm, shift))
    return prior, eligible


def collapse(tapes, ref, limits):
    index, batch = {}, []
    for name in policy.ROLES:
        u = tapes[name]
        for key, v in ((name, u), ('grid_'+name, encoder.quantize(ref, limits, u))):
            j = next((a for a, b in enumerate(batch) if np.array_equal(b, v)), len(batch))
            if j == len(batch):
                batch.append(v)
            index[key] = j
    x = np.stack(batch)
    assert x.shape[1:] == (46, 5) and abs(x).max() <= .8+1.e-12
    return index, x


def moves(cases, prior, bank, limits, arm, shift):
    previous = None
    for case in cases:
        meta, state, p, req, vals = case
        panel, i, _ = order(case)
        if previous is None or previous[0] != panel:
            history = policy.History(prior)
        if previous != (panel, i):
            history.start()
        previous = (panel, i)
        tick = meta['at']
        ref = np.asarray(p['obs'][tick][3][:5])
        f = np.asarray(req['choice']['f'])
        rev = req['revision']
        initial = motor.read(bank, f, ref, limits)
        if rev['length'] <= 4:
            # Keep the historical read-four revision in all roles on these five.
            base = archive.correct(bank, f, ref, limits, initial, rev['weight']*np.array(rev['delta']),
                                   vals['carry'])
            ctx = None
        else:
            assert not rev['changed']
            base = initial
            ctx = policy.context(f, base, ref, limits, arm, shift)
        details = {}
        actions = dict.fromkeys(policy.ROLES, base)
        if ctx is not None:
            estimates = history.predict(ctx)
            details.update(t=ctx[1], gap=ctx[4].tolist(),
                           estimates={k: v.tolist() for k, v in estimates.items()})
            for role, value in estimates.items():
                actions[role] = policy.issue(ctx, value, base, limits, arm)
        index, tapes = collapse(actions, ref, limits)
        obs = window(p, tick, req)
        np.testing.assert_array_equal(tapes[0, :len(obs)], np.array(p['actions'][tick:tick+len(obs)])[:, :5])
        error = policy.discrepancy(ctx, obs, arm, shift)
        row = dict(meta, panel=panel, i=i, length=rev['length'], verified=len(obs), k=0,
                   origin=ref.tolist(), index=index, details=details,
                   label=None if error is None else error.tolist(),
                   n={k: m.n for k, m in history.models.items()})
        yield row, tapes, (state, p, tick, req, p['placements']['delivered'][meta['leg']])
        history.learn(ctx, error)


def main():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay, intercept_memory_trials as train
    assert not TRIALS.exists() and not RESULT.exists()
    modules = (job, job.fork, job.engine, job.engine.native, job.engine.native.advance,
               job.engine.access, replay, replay.model, long, long.P.cache, long.C, long.C.B,
               long.C.L.F, long.P.E, t, t.A, train, trial, body)
    files = {long.C.L.F.CPP, body.MODEL, *[Path(m.__file__) for m in modules]}
    cases, games, shift = inputs(files)
    bank = train.training(files)[0]
    arm = body.Arm()
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows = []
    try:
        prior, eligible = practice(games, bank, limits, arm, shift)
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for row, tapes, item in moves(cases, prior, bank, limits, arm, shift):
                if cpu() >= 340.:
                    break
                s = item[0]
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                trial.evaluate(t, job, replay, (long, sim, arena), cut, tapes, row, item)
                rows.append(row)
                if len(rows) == 1 or len(rows) % 10 == 0:
                    print(len(rows), len(cases), cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    archive.run.save(TRIALS, dict(rows=rows, pins=pins(files), heights=trial.HEIGHTS,
                                   limits=limits.tolist(), practice=[prior.n, eligible], cpu=cpu()))
    print('complete', len(rows), cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
