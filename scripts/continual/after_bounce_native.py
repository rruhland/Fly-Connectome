"""CL1837. Reissue corrections in isolation at matched incoming native states."""
from copy import deepcopy
from pathlib import Path
import json
import os
import sys
import numpy as np

from . import after_bounce as policy, after_bounce_capture as archive
from . import rally_reuse_screen as source
from .after_bounce import ROLES, LEARNERS
from .after_bounce_capture import ROOT, CUTS, REPORT, cpu, digest, pins, study, read

DIRECT = ROOT / 'DIRECT.md'
OUT = ROOT / 'trials.json.gz'
HEIGHTS = [0., -1., 1., -.75, -.5, -.25, .25, .5, .75]


def inputs(files):
    """Load and match public observations, movements and grade-only physical states."""
    assert digest(source.PRACTICE) == source.LOCKS[source.PRACTICE]
    report = json.loads(REPORT.read_bytes())
    assert all(digest(k) == h for k, h in report['pins'].items())
    files.update({DIRECT, REPORT, CUTS, source.PRACTICE, Path(__file__), *map(Path, report['pins'])})
    files.update(Path(m.__file__) for m in (source, policy, policy.tracking, policy.tracking.flight,
                                           policy.arrival_clock))
    with np.load(CUTS) as f:
        states = [dict(zip(f.files, row, strict=True)) for row in zip(*map(f.get, f.files), strict=True)]
    games = read(source.PRACTICE)['games']
    earlier_ids = {p['card']['id'] for g in games for p in g['points']}
    cases = []
    for i, _, g in archive.games(files):
        p = g['points'][-1]
        assert p['card']['id'] not in earlier_ids
        for j, tick, req, outcome in archive.offers(g):
            state = states[len(cases)]
            assert (i, j, tick) == (state['i'], state['j'], state['at'])
            cases.append((state, p, tick, req, outcome))
    assert len(cases) == len(states) == 180
    return games, cases


def proposals(games, cases, limits, arm, shift):
    """Yield public-prefix decisions before reading this trial's later calibration label."""
    prior = policy.practice(games)
    memories = policy.memories(prior)
    weights = policy.tracking.practice(games).weights()
    for s, p, tick, req, outcome in cases:
        i, j = int(s['i']), int(s['j'])
        if j == 1:
            memories['reset'] = deepcopy(prior)
        ref = np.asarray(p['obs'][tick][3][:5])
        rev = req['revision']
        # Only the original proposal as of the fourth read. No recovery commands.
        base = s['proposal']
        ready = req.get('recovery', req['tick']+len(base))-req['tick']
        n = min(len(base), len(p['obs'])-tick, ready)
        np.testing.assert_array_equal(base[:n], np.asarray(p['actions'][tick:tick+n])[:, :5])
        sample = policy.sight(o[1] for o in p['obs'][tick:tick+n])
        f = policy.early(req['choice']['f'], rev)
        actions, details = policy.decide(arm, shift, limits, weights, memories, ref, base, f, sample)
        k = None if sample is None else sample[0]
        label = rev.get('later')
        if sample is not None:
            assert k < n and ('learned_at' not in rev or k < rev['learned_at'])
            assert all(np.array_equal(tape[:k], base[:k]) for tape in actions.values())
        # Collapse a branch only on exact equality of all 46 writes.
        tapes, index = [], {}
        for role in ROLES:
            tape = actions[role]
            assert tape.shape == (46, 5) and np.max(abs(tape)) <= .8
            match = next((m for m, x in enumerate(tapes) if np.array_equal(x, tape)), None)
            if match is None:
                match = len(tapes)
                tapes.append(tape)
            index[role] = match
        row = dict(i=i, j=j, k=k, at=tick, n={r: m.n for r, m in memories.items()}, verified=n,
                   label=label, learned_at=rev.get('learned_at'), early=f.tolist(),
                   details=details, index=index)
        yield row, np.stack(tapes), (s, p, tick, req, outcome)
        for role, model in memories.items():
            if role != 'fixed':
                model.observe(sample, label)


def evaluate(t, job, replay, env, cut, tapes, row, item):
    state, p, tick, req, outcome = item
    batch = np.pad(tapes, ((0, 0), (0, replay.model.HORIZON-tapes.shape[1]), (0, 0)))
    row.update(tapes=tapes.tolist(), wins=[], hits=[])
    for h, mm in enumerate(HEIGHTS):
        if h == 3 and len(set(row['wins'][0])) == 1:
            break
        start = t.A.shifted(env[2], cut, mm/1000.) if mm else cut
        out, q, steps = replay.proof(job, env, start, batch)
        row['wins'].append(out['legal'].astype(bool).tolist())
        row['hits'].append((out['approach'][:, 18] == 1).tolist())
        if not h:
            assert row['wins'][0][0] == outcome['near_landed']
            assert row['hits'][0][0] == (outcome['near_contact'] is not None)
            n = min(row['verified'], steps[0])
            if outcome['near_contact']:
                n = min(n, outcome['near_contact']['step']-tick)
            assert n > 0 and (row['k'] is None or row['k'] < n)
            historical = np.asarray([obs[2] for obs in p['obs'][tick:tick+n]])
            np.testing.assert_allclose(q[0, :n], historical, atol=1e-10, rtol=0)
            if len(tapes) > 1:
                k = row['k']
                assert min(steps) > k
                assert np.all(q[:, :k+1] == q[0, :k+1])
            row.update(measured=n, steps=steps, q=[a[:b].tolist() for a, b in zip(q, steps)],
                       approach=[replay.finite(v) for v in out['approach']],
                       exit=[replay.finite(v) for v in out['exit']])


def run():
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import braking_credit as job, late_meeting_drive as replay
    assert not OUT.exists()
    modules = (job, job.fork, job.engine, job.engine.native, job.engine.native.advance,
               job.engine.access, replay, replay.model, long, long.P.cache, long.C, long.C.B,
               long.C.L.F, long.P.E, t, t.A, body)
    files = {body.MODEL, job.engine.forecast.optics.gap.DATA, long.C.L.F.CPP,
             *[Path(m.__file__) for m in modules]}
    games, cases = inputs(files)
    shift, arm = job.engine.load_shift(), body.Arm()
    core, = os.sched_getaffinity(0)
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    rows = []
    limits = hand.limits[:, :5]
    budget = 805.-json.loads(REPORT.read_bytes())['cpu']
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for row, tapes, case in proposals(games, cases, limits, arm, shift):
                state = case[0]
                args = (np.zeros_like(hand.actor.gain), state['q'], state['prev'], state['ref'], hand.limits[0])
                cut = long.P.cache._Cut(state['state'], False, args)
                evaluate(t, job, replay, (long, sim, arena), cut, tapes, row, case)
                rows.append(row)
                if len(rows) == 1 or len(rows) % 20 == 0:
                    print(len(rows), round(cpu(), 2), flush=True)
                if cpu() >= budget:
                    break
    finally:
        arena.close()
        stock.close()
    study.save(OUT, dict(pins=pins(files), rows=rows, roles=ROLES, limits=limits.tolist(),
                        heights=HEIGHTS, cpu=cpu(), budget=budget))
    print('complete', len(rows), cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
