"""CL923. Compare the same incoming states at recorded and assisted readiness."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import reverse_reach as teach, body_start as body, smooth_recovery as settle, landing_freedom as prior
from .landing_freedom import states, engine, memory, study, load, worker, digest
from .reverse_reach import ROOT, fit

POSTURES = Path('artifacts/cl604_ready_set/results.json')


def prepare(a, hand, long, guard, s, goal):
    import mujoco
    from scripts.experimental import tt29_rally_physics as phy
    body.restore(s, a, hand, long)
    q, v, c = body.axes(a)
    inc = a._joint_increments[c]
    torque = a.model.actuator_forcerange[c].copy()
    d = a.data
    # Standalone movement with the ball out of the way. Only the arm
    # and grasped tool are later transplanted into each recorded state.
    d.qpos[a._ball_joint] += 10.
    initial = d.ctrl[c][:5].copy()
    for i in range(96):
        prev = a.joints.copy()
        for k in range(8):
            w = np.clip((8*i+k+1)/(8*50), 0., 1.)
            d.ctrl[c[:5]] = initial+(goal-initial)*(3.-2.*w)*w**2
            assert np.all(abs((goal-initial)*1.5/400) <= .8*inc[:5])
            rate = d.qvel[a._near_dofs]/phy.NOMINAL_NO_LOAD
            a.model.actuator_forcerange[c] = torque*np.clip(1+rate[:, None]*[1., -1.], 0., 1.)
            mujoco.mj_step(a.model, d)
            a.model.actuator_forcerange[c] = torque
        assert not guard.violations(d, update=False)
    return dict(qpos=d.qpos[q].copy(), qvel=d.qvel[v].copy(), warm=d.qacc_warmstart[v].copy(),
                ref=d.ctrl[c].copy(), prev=prev)


def evaluate(t, long, a, sim, hand, s, actions):
    cut = body.restore(s, a, hand, long)
    assert not s['received'] and not s['latch'] and np.max(abs(actions)) <= .8
    wins, hits = [], []
    for dz in (0., -.001, .001):
        case = cut if not dz else t.A.shifted(a, cut, dz)
        out, _ = engine.native.advance.extended(a, sim, case, False, actions)
        wins.append(out['legal'].astype(bool).tolist())
        hits.append((out['approach'][:, 18] == 1).tolist())
    return dict(wins=wins, hits=hits, stamp=study.prior.stamp(actions),
                variation=abs(np.diff(actions, axis=1)).sum((1, 2)).tolist())


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as sensor, tt29_rally_physics as phy
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md', Path(__file__), long.C.L.F.CPP, sensor.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (teach, fit, teach.geometry, body, settle, prior, study,
        states, states.capture, memory, worker, engine, engine.access, engine.access.stand, engine.native,
        advance, advance.a, t, t.A, long, long.C, long.C.B, long.C.L.F, long.P.cache, long.P.E, sensor, phy))
    practice = load(fit.PRACTICE, files)['games']
    cap = np.maximum(fit.speeds(practice), settle.speeds(practice))
    goal = np.array(load(POSTURES, files)['frozen'])
    arm, shift = sensor.Arm(), engine.load_shift()
    old = load(states.ROOT/f'case-{slot}.json.gz', files)['rows']
    edge = load(prior.ROOT/f'case-{slot}.json.gz', files)['rows']
    a, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    cap = np.minimum(cap, .8*hand.limits[0, :5])
    rows, donor = [], None
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a), patch.object(advance, 'LEAD', 14):
            for b, v, (s, p, tick, j, r, h) in zip(old, edge, states.cases(slot, files), strict=True):
                assert b['id'] == v['id'] == p['card']['id'] and b['leg'] == v['leg'] == j
                if donor is None:
                    donor = prepare(a, hand, long, guard, s, goal)
                if b['length'] <= 4 or v['offset'] <= .055:
                    continue
                row = dict(id=b['id'], game=b['game'], leg=j, f=b['f'], offset=v['offset'])
                rows.append(row)
                f = np.array(b['f'])
                changed = body.swap(a, hand, long, s, donor)
                for key, state in [('original', s), ('mixed', changed)]:
                    if state is None:
                        row[key] = None
                        continue
                    engine.access.relocate(a, state, hand, long, np.zeros(3))
                    if guard.violations(a.data, update=False):
                        assert key == 'mixed'
                        row[key] = None
                        continue
                    ref = np.array(h['ref']) if key == 'original' else state['ref'][:5]
                    fitted = teach.solve(arm, shift, ref, cap, f, hand.limits[:, :5])
                    codes = [x['code'] for x in fitted]
                    if key == 'original':
                        codes.append(b['code'])
                    actions = np.stack([memory.decode(np.array(c), f[2]*60., ref, hand.limits) for c in codes])
                    with engine.native.source.surface(a, sim, engine.LEVELS['regular']):
                        result = evaluate(t, long, a, sim, hand, state, actions)
                    if key == 'original':
                        assert [y[-1] for y in result['wins']] == [w[0] for w in b['wins']]
                    row[key] = dict(result, fitted=fitted, ref=ref.tolist(),
                                    choice=int(np.argmin([x['cost'] for x in fitted])))
                print(slot, b['id'], j, *(x['wins'][0] if x else [] for x in (row['original'], row['mixed'])), flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cap=cap.tolist(), cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
