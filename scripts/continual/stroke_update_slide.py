"""CL1859 second question. Protect both components and allow a change of drive."""
import os
from pathlib import Path
import sys

import numpy as np

from . import stroke_update_native as study
from . import return_effect as contrast
from .stroke_update_native import ROOT, policy, data, digest, pins, cpu, read, trial

PLAN = ROOT/'SLIDE.md'
LOCK = 'c159646452fe52e2cd6abaa5c214345ef22ab4a309a7975a6bb74e6cafc97a2f'
OUT = ROOT/'slide.json.gz'
RESULT = ROOT/'slide.json'


def inputs(files):
    from . import stroke_states as states, swing_states as swing, packet_duel_native as old
    from . import stroke_attribution as original

    assert digest(PLAN) == LOCK and digest(data.PRACTICE) == data.LOCKS[data.PRACTICE]
    files.update({PLAN, Path(__file__), study.SHIFT, data.PRACTICE})
    files.update(Path(m.__file__) for m in (states, swing, old, original, original.prior,
                 states.capture, policy, contrast, policy.blade, policy.blade.tracking,
                 policy.blade.tracking.flight, policy.blade.arrival_clock, study, study.encoder,
                 study.encoder.sensor, study.motor, data))
    cases = [(panel, i, case) for panel, i, case in old.cases(states, swing, files)
             if panel != 909 and case[3]]
    cases.sort(key=lambda r: (r[0], r[1], r[2][3]))
    assert len(cases) == 228
    games = read(data.PRACTICE)['games']
    bank, excluded, _ = original.prior.training(files)
    used = set(excluded) | {p['card']['id'] for g in games for p in g['points']}
    ids = {panel: {c[1]['card']['id'] for k, _, c in cases if k == panel} for panel in (914, 1102)}
    assert ids[914].isdisjoint(ids[1102]) and (ids[914] | ids[1102]).isdisjoint(used)
    with np.load(study.SHIFT) as z:
        shift = z['shift']
    return cases, games, shift, bank, original.replay


def command(ctx, error, tape, f, limits, arm):
    refs, t, q, normal, gap, _ = ctx
    offset = gap+error
    if np.linalg.norm(offset) <= .065:
        return tape, None
    j = int(t)
    velocity = refs[j+1]-refs[j]
    change, info = contrast.impact(arm, f, (t, q, normal, offset), velocity,
                                   limits, refs, 'locked')
    basis = contrast.pulse(len(tape), 0, t)
    change = np.diff(basis, axis=0)@change[:10].reshape(2, 5)
    return np.clip(tape+change/limits[0, :5], -.8, .8), float(np.linalg.norm(info['residual']))


def moves(cases, prior, bank, limits, arm, shift, replay):
    previous = None
    for panel, i, (s, p, at, j, req, h) in cases:
        if previous is None or previous[0] != panel:
            history = policy.History(prior)
        if previous != (panel, i):
            history.start()
        previous = (panel, i)
        ref = np.asarray(p['obs'][at][3][:5])
        np.testing.assert_array_equal(ref, h['ref'][:5])
        f, rev = np.asarray(req['choice']['f']), req['revision']
        base = replay(bank, f, ref, limits, rev)
        ctx = None
        if rev['length'] > 4:
            assert not rev['changed']
            ctx = policy.context(f, base, ref, limits, arm, shift)
        details = {}
        actions = dict.fromkeys(policy.ROLES, base)
        if ctx is not None:
            estimates = history.predict(ctx)
            details.update(t=ctx[1], gap=ctx[4].tolist(), residual={},
                           estimates={k: v.tolist() for k, v in estimates.items()})
            for role, value in estimates.items():
                actions[role], details['residual'][role] = command(ctx, value, base, f, limits, arm)
        index, tapes = study.collapse(actions, ref, limits)
        obs = study.window(p, at, req)
        np.testing.assert_array_equal(tapes[0, :len(obs)], np.array(p['actions'][at:at+len(obs)])[:, :5])
        error = policy.discrepancy(ctx, obs, arm, shift)
        row = dict(key=f'{panel}-{i}', j=j, at=at, panel=panel, i=i, length=rev['length'], verified=len(obs), k=0,
                   origin=ref.tolist(), index=index, details=details,
                   label=None if error is None else error.tolist(),
                   n={k: m.n for k, m in history.models.items()})
        yield row, tapes, (s, p, at, req, p['placements']['delivered'][j])
        history.learn(ctx, error)


def main():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay

    assert not OUT.exists() and not RESULT.exists()
    modules = (job, job.fork, job.engine, job.engine.native, job.engine.native.advance,
               job.engine.access, replay, replay.model, long, long.P.cache, long.C, long.C.B,
               long.C.L.F, long.P.E, t, t.A, trial, body)
    files = {long.C.L.F.CPP, body.MODEL, *[Path(m.__file__) for m in modules]}
    cases, games, shift, bank, original = inputs(files)
    arm = body.Arm()
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    rows = []
    try:
        prior, eligible = study.practice(games, bank, limits, arm, shift)
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for row, tapes, item in moves(cases, prior, bank, limits, arm, shift, original):
                if cpu() >= 245.:
                    break
                s = item[0]
                args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                cut = long.P.cache._Cut(s['state'], False, args)
                trial.evaluate(t, job, replay, (long, sim, arena), cut, tapes, row, item)
                rows.append(row)
                if len(rows) == 1 or len(rows) % 20 == 0:
                    print(len(rows), len(cases), cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    study.archive.run.save(OUT, dict(rows=rows, pins=pins(files), heights=trial.HEIGHTS,
                                     limits=limits.tolist(), practice=[prior.n, eligible], cpu=cpu()))
    print('complete', len(rows), cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
