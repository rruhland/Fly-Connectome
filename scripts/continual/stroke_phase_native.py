"""CL1935. Paired awards on recorded native arrivals with common public prefixes."""
from pathlib import Path
import sys
from time import thread_time_ns

import numpy as np

from . import stroke_phase as policy
from .after_bounce_native import study, read, pins, digest, cpu

ROOT = Path('artifacts/cl1935_stroke_phase')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'e82bedb8c0dda3a7d37ca4d9c446a0c6b4a3e632d111b2f1ff6ad3703ed55f2c'
TRAIN = Path('artifacts/cl909_intercept_games/carry/live-3.json.gz')
SHIFT = Path('artifacts/cl159_signed_gap/observations.npz')
PRACTICE = ROOT/'panel_909.json.gz'


def cases(panel, files):
    from . import stroke_states as states, swing_states as swing
    files.update([Path(m.__file__) for m in (states, states.capture, swing)])
    records = []
    for slot in range(4):
        for case in (swing if panel == 1102 else states).cases(slot, files):
            index = int(case[0]['index'][0])
            if panel != 1102 and (909, 914)[index//24] != panel:
                continue
            if case[3]:
                records.append((index % 24, case))
    return sorted(records, key=lambda item: (item[0], item[1][3]))


def rebuild(original, bank, r, ref, limits):
    f = np.asarray(r['choice']['f'])
    active = policy.previous.early(f, r['revision'])
    idx, w = original.memory.address(bank[0], active)
    clock = float(max(7., active[2]*60+w@bank[1][idx, 10]))
    tape = original.replay(bank, f, ref, limits, r['revision'])
    return active, clock, tape


def query(arm, shift, weights, limits, base, f, clock, obs, model):
    sight = policy.renewed(row[1] for row in obs)
    row = None
    if sight is not None:
        row = policy.observe(arm, shift, weights, limits, base, f, clock,
                             sight, obs[sight[0]][2], np.asarray(obs[0][3]))
    if model is None:
        return row, {}, None, None
    choices, detail = model.decide(row)
    chosen = base if row is None else policy.shift_tape(base, row['k'], clock,
                                                       policy.STEPS[choices['learned']])
    return row, choices, detail, chosen


def evaluate(item, original, bank, limits, arm, shift, weights, model, hand, env, t, job, replay):
    i, (s, p, tick, j, r, h) = item
    assert not s['received'] and not s['latch']
    early, clock, base = rebuild(original, bank, r, np.asarray(h['ref'][:5]), limits)
    count = min(len(base), len(p['obs'])-tick, r.get('recovery', tick+len(base))-tick)
    np.testing.assert_array_equal(base[:count], np.array(p['actions'][tick:tick+count])[:, :5])
    track = p['obs'][tick:tick+count]
    before = thread_time_ns()
    obs, choices, detail, chosen = query(arm, shift, weights, limits, base, early, clock, track, model)
    elapsed = (thread_time_ns()-before)/1000
    k = obs['k'] if obs else None
    if k is not None:
        assert 4 < k < count
        tapes = [policy.shift_tape(base, k, clock, dx) for dx in policy.STEPS]
        if chosen is not None:
            assert np.array_equal(chosen, tapes[choices['learned']])
    else:
        tapes = [base]
    long, sim, a = env
    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
    cut = long.P.cache._Cut(s['state'], False, args)
    batch = np.pad(np.stack(tapes), ((0, 0), (0, replay.model.HORIZON-len(base)), (0, 0)))
    record = dict(i=i, j=j, uid=p['card']['id'], at=tick, verified=count, obs=obs, choices=choices,
                  detail=detail, clock=clock, early=early.tolist(), base=base.tolist(),
                  wins=[], hits=[], control_us=elapsed)
    for mm in (0., -1., 1.):
        fork = t.A.shifted(a, cut, mm/1000.) if mm else cut
        out, q, n = replay.proof(job, env, fork, batch)
        record['wins'].append(out['legal'].astype(bool).tolist())
        record['hits'].append((out['approach'][:, 18] == 1).tolist())
        if not mm:
            truth = p['placements']['delivered'][j]
            assert record['wins'][0][0] == truth['near_landed']
            assert record['hits'][0][0] == (truth['near_contact'] is not None)
            measured = min(count, n[0])
            if truth['near_contact']:
                measured = min(measured, truth['near_contact']['step']-tick)
            np.testing.assert_allclose(q[0, :measured], [o[2] for o in track[:measured]], atol=1.e-10, rtol=0.)
            if k is not None:
                assert k < measured and np.all(q[:, :k+1] == q[0, :k+1])
                assert np.all(batch[:, :k] == batch[0, :k])
            record.update(measured=measured, q=[z[:m].tolist() for z, m in zip(q, n)],
                          exit=[replay.finite(z) for z in out['exit']],
                          approach=[replay.finite(z) for z in out['approach']])
    return record


def counts(rows):
    performance = {}
    all_wins = np.array([r['wins'][0][0] for r in rows], bool)
    for role in policy.ROLES if rows[0]['choices'] else ():
        wins = np.array([r['wins'][0][r['choices'][role]] for r in rows], bool)
        performance[role] = [int(wins.sum()), int((wins & ~all_wins).sum()), int((~wins & all_wins).sum())]
    return dict(offers=len(rows), active=sum(r['obs'] is not None for r in rows),
                ordinary=int(all_wins.sum()), possible=sum(any(r['wins'][0]) for r in rows), roles=performance)


def run():
    from . import stroke_attribution as original, braking_credit as job, late_meeting_drive as replay
    from scripts.experimental import tt1065_rotary_transfer as body, tt1432_long_cut as long
    from scripts.experimental import tt2310_rapid_practice as t
    assert digest(PLAN) == LOCK
    files = {PLAN, Path(__file__), TRAIN, SHIFT, body.MODEL, long.C.L.F.CPP}
    modules = (policy, policy.previous, policy.previous.arrival_clock, policy.TRACK, policy.TRACK.flight,
               original, original.memory, original.prior, job, job.fork, job.engine, job.engine.access,
               job.engine.native, job.engine.native.advance, replay, replay.model,
               long, long.C, long.C.B, long.P.cache, long.P.E, t, t.A, body)
    files.update(Path(m.__file__) for m in modules)
    bank, excluded, _ = original.prior.training(files)
    practice = read(TRAIN)['games']
    weights = policy.TRACK.practice(practice).weights()
    shift, arm = np.load(SHIFT)['shift'], body.Arm()
    a, hand, sim, stock, guard = job.engine.access.setup(t, 2, np.zeros(3))
    limits = hand.limits[:, :5]
    seen = set(excluded)
    model = None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            for panel in (909, 914, 1102):
                target = ROOT/f'panel_{panel}.json.gz'
                inputs = cases(panel, files)
                ids = {case[1]['card']['id'] for _, case in inputs}
                assert seen.isdisjoint(ids)
                seen.update(ids)
                rows = []
                for item in inputs:
                    rows.append(evaluate(item, original, bank, limits, arm, shift, weights, model, hand,
                                         (long, sim, a), t, job, replay))
                    if len(rows) % 25 == 0:
                        print(panel, len(rows), round(cpu(), 2), flush=True)
                result = counts(rows)
                print(panel, result, round(cpu(), 2), flush=True)
                assert not target.exists()
                study.save(target, dict(rows=rows, summary=result, limits=limits.tolist(),
                                        weights=weights.tolist(), pins=pins(files), cpu=cpu()))
                files.add(target)
                if panel == 909:
                    model = policy.Model(rows)
                if panel == 914 and not any(v[0] > result['ordinary'] for v in result['roles'].values()):
                    break
    finally:
        a.close()
        stock.close()


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
