"""CL1917 supplement. Freeze optics for the continuously retimed control."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import branch_servo_exchange as trial
from .branch_servo_exchange import ROOT, native, game, capture, cpu, pins, digest, read, study

PLAN = ROOT/'TIMING.md'
LOCK = 'c1d4cf615bc47dabf9221b3e43c87634a59f744eb771cd3577249d8ff312c150'
OUT = ROOT/'timing.json.gz'


def command(actor, x, q, ref):
    return actor.command(x if actor.choice.read is None else None, q, ref)


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import intercept_games as motor
    assert not OUT.exists() and digest(PLAN) == LOCK
    files = {Path(__file__), PLAN, trial.OUT}
    case, build, _, _ = trial.teach(files)
    _, j, start, at, _, _, point, _ = case
    stock = motor.game.game.cap.opening
    ready = read(native.source.smooth.GAME)['ready']
    rows = []
    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        a, (camera, rig, stride, lo, hi) = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for amount in (20, -15):
                for alt in (False, True):
                    draw = capture.alternate(far.Q.S.draw, j) if alt else far.Q.S.draw
                    a.launch(point['shot'], card=point['card'])
                    a.partner.reset(seed=point['card']['seed'])
                    sensor = roi.observer(rig, a.control_dt, False, camera)
                    ref = np.array(ready)
                    receipt = False
                    obs, actions, requests = [], [], []
                    with patch.object(far.Q.S, 'draw', trial.shifted(draw, j, amount, requests)):
                        for k in range(start+200):
                            q = a.joints.copy()
                            _, x, *_ = sensor.step(k, camera, q)
                            visible = None if x is None else x.tolist()
                            sample = [receipt, visible, q[:5].tolist(), ref[:5].tolist()]
                            if k <= start:
                                assert sample == point['obs'][k]
                            if k < start:
                                u = np.asarray(point['actions'][k])
                            else:
                                if k == start:
                                    player = build(ref, visible, 'timing')
                                obs.append(sample)
                                rate = command(player, visible, q[:5], ref[:5])
                                u = np.r_[rate, 0.]
                                actions.append(rate.tolist())
                            assert abs(u).max() <= .8
                            ref = np.clip(ref+stride*u, lo, hi)
                            before = len(a.events)
                            _, _, done, cap, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
                            assert not cap
                            receipt = any(e['kind'] == 'legal_return' and e['side'] == 1
                                          for e in a.events[before:])
                            if done or (receipt and k >= at):
                                break
                        else:
                            raise ValueError('unresolved exchange')
                    agent = player.choice
                    rows.append(dict(alternate=alt, amount=amount, requests=requests, mode='timing_first',
                                     branch=agent.branch, read=agent.read, award=receipt, start=start,
                                     obs=obs, actions=actions, log=player.log, oracle=None,
                                     events=[e for e in a.events if e['step'] >= start]))
                    print(amount, alt, receipt, cpu(), flush=True)
    study.save(OUT, dict(rows=rows, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
