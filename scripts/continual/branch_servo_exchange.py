"""CL1917. Physical re-observation, matched target variations and controls."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import branch_servo as policy, forked_intercept_exchange as game, arrival_clock
from .forked_intercept_exchange import native, capture, read, digest, cpu, study, pins

ROOT = Path('artifacts/cl1917_branch_servo')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'ec2653498d4530bf9cfd48665e31785d318819baee53f9c0088852cec7da9556'
OUT = ROOT/'exchanges.json.gz'
SHIFT = Path('artifacts/cl159_signed_gap/observations.npz')
MODES = ('unchanged', 'full', 'first', 'timing', 'reverse', 'hindsight')


def teach(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    assert digest(PLAN) == LOCK
    files.update([PLAN, Path(__file__), Path(policy.__file__), Path(body.__file__),
                  Path(arrival_clock.__file__), SHIFT, game.OUT, body.MODEL])
    prior, items = game.practice(files)
    bank = game.lessons(prior, items)
    case, = [case for case, _, _ in items if case[:2] == (4, 3)]
    arm = body.Arm()
    practice = read(game.OUT)['rows']
    traces = [r['obs'] for r in practice]
    beta = policy.response(traces)
    shift = np.load(SHIFT)['shift']
    pair = [r for r in practice if r['i'] == 4]
    assert [r['branch'] for r in pair] == [0, 1]
    branches = [policy.Practice(r['obs'], arm, shift) for r in pair]
    limits = np.array(prior['limits'])

    def start(ref, x, mode, hindsight=None):
        agent, selected, _ = bank.recall(ref, x, limits)
        assert selected == 1
        return policy.Servo(agent, branches, beta, arm, mode, hindsight)

    return case, start, branches, beta


def shifted(draw, j, amount, log):
    def target(card, leg, *args, **kwargs):
        old = draw(card, leg, *args, **kwargs)
        if leg != j:
            return old
        out = list(old)
        out[0] = float(out[0]-np.sign(out[0])*amount/1000)
        log.append([old, out])
        return out
    return target


def hindsight_delta(baseline, p):
    """Final matched public difference. Diagnostic only, with future knowledge."""
    readout = policy.Arrival(p.plane)
    result = []
    for obs, f in zip(baseline['obs'][:p.hit+1], p.forecast):
        actual = readout.read(obs[1])
        if actual is not None and f is not None:
            result.append(actual[:3]-f[:3])
    return result[-1].tolist()


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import intercept_games as motor
    assert not OUT.exists()
    files = set()
    case, build, branches, beta = teach(files)
    i, j, start, at, _, _, point, _ = case
    stock = motor.game.game.cap.opening
    ready = read(native.source.smooth.GAME)['ready']
    rows = []
    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        a, res = env.S.M.WORLD[0]
        camera, rig, stride, lo, hi = res
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for amount in (0, 20, -15):
                for alt in (False, True):
                    draw = capture.alternate(far.Q.S.draw, j) if alt else far.Q.S.draw
                    future = None
                    for mode in (MODES if amount else MODES[:2]):
                        oracle = future if mode == 'hindsight' else None
                        a.launch(point['shot'], card=point['card'])
                        a.partner.reset(seed=point['card']['seed'])
                        sensor = roi.observer(rig, a.control_dt, False, camera)
                        ref = np.array(ready)
                        receipt = False
                        obs, actions, requests = [], [], []
                        with patch.object(far.Q.S, 'draw', shifted(draw, j, amount, requests)):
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
                                        player = build(ref, visible, mode, oracle)
                                    obs.append(sample)
                                    rate = player.command(visible, q[:5], ref[:5])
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
                        row = dict(i=i, j=j, alternate=alt, amount=amount, requests=requests, mode=mode,
                                   branch=agent.branch, read=agent.read, award=receipt, start=start, last=k,
                                   obs=obs, actions=actions, log=player.log, oracle=oracle,
                                   events=[e for e in a.events if e['step'] >= start])
                        rows.append(row)
                        if mode == 'unchanged' and amount:
                            future = hindsight_delta(row, branches[agent.branch])
                        contact = [e['step']-start for e in row['events']
                                   if e.get('side') == 1 and e['kind'] == 'contact']
                        print(amount, alt, mode, agent.branch, contact, receipt, cpu(), flush=True)
    study.save(OUT, dict(rows=rows, beta=beta.tolist(), pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
