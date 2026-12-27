"""CL1731. Obtain paired practice outcomes only on disjoint CL909 native cuts."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path('artifacts/cl1731_paired_endings')
PLAN = '9d3e481eefd4a894676bc4e18ae4c0e48ee8f9fe42a6888c7c1fd0771ea7be71'


def main():
    out = ROOT/'practice.json.gz'
    if out.exists():
        raise FileExistsError(out)
    from . import early_refit as model, late_meeting_drive as drive, stroke_attribution as original
    from . import stroke_states as states, braking_credit as job, intercept_memory_trials as direct
    from .late_meeting_capture import cpu, pins, digest
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    plan = ROOT/'PROTOCOL.md'
    assert digest(plan) == PLAN
    modules = (model, model.prior, model.meeting, model.pace.target, drive, original,
               states, states.capture, job, job.engine, job.engine.native, job.fork, direct,
               direct.memory, direct.practice, long, t, body, long.P.cache, long.C.L.F)
    files = {plan, Path(__file__), long.C.L.F.CPP, body.MODEL, job.engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in modules)
    bank, excluded, _ = direct.training(files)
    games = direct.load(states.PANELS[0], files)['games']
    cases = sorted([r for slot in range(4) for r in states.cases(slot, files)
                    if r[0]['index'][0] < 24 and r[3]], key=lambda x: tuple(x[0]['index']))
    assert len(cases) == 159
    arm, shift = body.Arm(), job.engine.load_shift()
    core = min(os.sched_getaffinity(0))
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    budget = model.prior.learn(games, hand.limits)[0]['learned']
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for i, (s, p, tick, j, r, h) in enumerate(cases):
                if cpu() > 64:
                    break
                assert not s['received'] and not s['latch']
                game = int(s['index'][0])
                uid = p['card']['id']
                assert uid == games[game]['points'][0]['card']['id'] and uid not in excluded
                f, ref = np.asarray(r['choice']['f']), np.asarray(h['ref'][:5])
                info = model.pace.target.inputs(bank, arm, shift, f, ref, hand.limits)
                gap = float(np.linalg.norm(info[-1][0]))
                old = p['placements']['delivered'][j]
                row = dict(game=game, id=uid, leg=j, gap=gap, ordinary=old['near_landed'])
                if gap > model.meeting.THRESHOLD:
                    base = original.replay(bank, f, ref, hand.limits, r['revision'])
                    n = min(len(base), len(p['actions'])-tick, r.get('recovery', tick+46)-tick)
                    np.testing.assert_array_equal(base[:n], np.asarray(p['actions'][tick:tick+n])[:, :5])
                    tapes, fits = model.prior.refit(f, ref, info[0], budget, hand.limits, arm, shift)
                    batch = np.stack([np.pad(base, ((0, len(tapes[0])-len(base)), (0, 0))), tapes[0]])
                    assert np.max(abs(batch)) <= .8
                    args = (np.zeros_like(hand.actor.gain), s['q'], s['prev'], s['ref'], hand.limits[0])
                    cut = long.P.cache._Cut(s['state'], False, args)
                    result, q, steps = drive.proof(job, env, cut, batch)
                    wins = result['legal'].astype(bool).tolist()
                    hits = (result['approach'][:, 18] == 1).tolist()
                    assert wins[0] == row['ordinary'] and hits[0] == (old['near_contact'] is not None)
                    row.update(legal=wins, hit=hits, radius=fits[0]['radius'], fit=fits[0],
                               rates=batch.tolist(), q=[a[:k].tolist() for a, k in zip(q, steps, strict=True)])
                rows.append(row)
                if len(rows) % 40 == 0:
                    print(len(rows), cpu(), flush=True)
    finally:
        arena.close()
        stock.close()
    data = dict(rows=rows, budget=budget.tolist(), pins=pins(files), cpu=cpu())
    with out.open('xb') as f:
        f.write(gzip.compress(json.dumps(data, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    print(len(rows), sum('legal' in r for r in rows), cpu())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    main()
