"""CL882. Camera and encoder replays with paired, initially invisible impact changes."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import racket_drive as source, paired_vision as old, flight_lessons_score as audit
from . import contact_gain as gain

ROOT = Path('artifacts/cl882_impact_recall')


def replay(a, res, env, roi, p, tick, ready, command, damping):
    camera, rig, stride, lo, hi = res
    a.launch(p['shot'], card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig, a.control_dt, False, camera)
    ref = np.array(ready)
    history = []
    blade = a.model.geom('learner_racket')
    assert blade.solref[1] == -25.
    try:
        for j in range(tick+150):
            if j == tick:
                blade.solref[1] = -damping
            q = a.joints.copy()
            _, x, *_ = sensor.step(j, camera, q)
            row = [None if x is None else x.tolist(), q[:5].tolist(), ref[:5].tolist()]
            if j <= tick:
                assert row == p['obs'][j][1:]
            if j >= tick:
                history.append(row)
            if j < tick:
                u = np.asarray(p['actions'][j])
            elif j-tick < len(command):
                u = np.r_[command[j-tick], 0.]
            else:
                u = np.zeros(6)
            ref = np.clip(ref+stride*u, lo, hi)
            n = len(a.events)
            _, _, end, cap, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
            assert not cap
            won = j >= tick and any(e['kind'] == 'legal_return' and e['side'] == 1 for e in a.events[n:])
            if won or end:
                assert j >= tick
                contact = next((e['step']-tick for e in a.events if e['kind']=='contact' and e['side']==1), None)
                return dict(history=history, won=won, contact=contact)
        raise RuntimeError('No resolution')
    finally:
        blade.solref[1] = -25.


def observe(arm, shift, history):
    pose = arm.pose(np.array([h[1] for h in history]))
    pose[:, :3] += shift
    impact = next(gain.detect([h[0] for h in history], pose, 0.), None)
    if impact is None:
        return None
    u, v, w = (float(impact[k]) for k in ('speed', 'incoming', 'outgoing'))
    return dict(speed=u, incoming=v, outgoing=w, ratio=(w-v)/(u-v), read=int(impact['read']))


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi, tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    plan = env.S.C.NEAR.source.PLAN
    ready = old._read(plan)['ready']
    stand = old.capture.cuts.base.game.cap.opening.live.base.stand
    files = {plan, ROOT/'PROTOCOL.md', body.MODEL, source.engine.forecast.optics.gap.DATA, Path(__file__)}
    files.update(Path(m.__file__) for m in (old, source, audit, source.engine, old.capture, gain,
                 stand, w, w.W, w.N, far, env, roi, roi.ROI, env.S.C, env.S.V, body))
    cases = audit.load(source.ROOT/f'case-{slot}.json.gz', files)['rows']
    openings = {r['id']: r for r in cases if r['leg'] == 0}
    arm, shift = body.Arm(), source.engine.load_shift()
    rows = []
    with stand.arena_context():
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        old.capture.cuts.base.game.cap.opening.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for g, p, requests in source.job.cuts.points(slot, files):
                tick = next(t for t, (j, r) in requests.items() if not j and t == r['tick'])
                case = openings[p['card']['id']]
                row = dict(game=g, id=case['id'], tick=tick)
                for mode, level in source.LEVELS.items():
                    r = replay(a, res, env, roi, p, tick, ready, case['commands'][0], level)
                    assert r['won'] == case[mode]['awards'][0][0]
                    n = min(len(r['history']), case[mode]['steps'][0])
                    np.testing.assert_allclose([v[1] for v in r['history'][:n]],
                                               case[mode]['q'][0][:n], atol=1.e-10, rtol=0.)
                    row[mode] = dict(**r, measurement=observe(arm, shift, r['history']))
                rows.append(row)
                print(g, [row[k]['measurement'] for k in source.LEVELS], flush=True)
    old._write(ROOT/f'case-{slot}.json.gz', dict(rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files}))


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
