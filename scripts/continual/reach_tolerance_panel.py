"""CL1920. Matched responsive shots with a saved pre-contact prefix."""
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import reach_tolerance as policy, branch_servo_exchange as old
from .branch_servo_exchange import native, game, capture, cpu, pins, digest, read, study

ROOT = Path('artifacts/cl1920_reach_tolerance')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'f725c381e5ea959b71c37ddcbd41361e39a65bdc378ec3ea1943f73e9cbf681c'
CHANGES = (-.5, .5, -16, -14, 19, 21, -8, 8)
ROLES = ('unchanged', 'timing', 'full')


def teach(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import forked_intercept_transfer as transfer
    assert digest(PLAN) == LOCK
    files.update((PLAN, Path(__file__), Path(policy.__file__), Path(old.__file__),
                  Path(policy.motor.__file__), Path(body.__file__), body.MODEL, old.SHIFT,
                  old.OUT, game.OUT, transfer.OUT))
    prior, items = game.practice(files)
    bank = game.lessons(prior, items)
    arm = body.Arm()
    rows = read(game.OUT)['rows']
    shift = np.load(old.SHIFT)['shift']
    beta = policy.motor.response([r['obs'] for r in rows])
    lessons = []
    for case, _, _ in items:
        pair = [r for r in rows if r['i'] == case[0]]
        assert [r['branch'] for r in pair] == [0, 1]
        lessons.append([policy.lesson(r['obs'], arm, shift) for r in pair])
    limits = np.asarray(prior['limits'])

    def build(ref, x, mode, radius=policy.RADIUS):
        choice, ix, _ = bank.recall(ref, x, limits)
        assert choice is not None
        return policy.Player(choice, lessons[ix], beta, arm, mode, radius)

    held = {(r['i'], r['alternate'], amount): r for amount, records in
            [(0, rows), (20, read(transfer.OUT)['rows'])] for r in records}
    for r in read(old.OUT)['rows']:
        if r['mode'] == 'unchanged':
            held[r['i'], r['alternate'], r['amount']] = r
    return {item[0][0]: item[0] for item in items}, build, held


def change(draw, j, mm, requests):
    def shifted(card, leg, *args, **kwargs):
        target = draw(card, leg, *args, **kwargs)
        if leg != j:
            return target
        result = list(target)
        result[0] = float(target[0]-np.sign(target[0])*mm/1000)
        if abs(mm) == 8:
            result[1] += np.sign(mm)*.010
            result[3] += np.sign(mm)*.050
        requests.append([target, result])
        return result
    return shifted


class Snapshot:
    """Retain native resources and copy mutable physics, opponent and camera history."""
    def __init__(self, a, sensor, k, ref, receipt):
        self.k, self.ref, self.receipt = k, ref.copy(), receipt
        self.data = copy.copy(a.data)
        self.arena = copy.deepcopy({k: v for k, v in vars(a).items()
                                    if k not in ('model', 'data', 'partner', 'launches')})
        self.partner = copy.deepcopy({k: v for k, v in vars(a.partner).items()
                                      if k not in ('arena', 'atlas', 'impact', 'flight', 'advance')})
        self.sensor = sensor

    def restore(self, a):
        import mujoco
        mujoco.mj_copyData(a.data, a.model, self.data)
        vars(a).update(copy.deepcopy(self.arena))
        vars(a.partner).update(copy.deepcopy(self.partner))
        # Keep separate keys in the far partner's per-launch footwork cache.
        a.launches += 1
        s = self.sensor
        shared = {id(v): v for v in (s.camera.native, s.camera.wide)}
        shared.update({id(v): v.copy() for v in (s.K, s.K_odd)})
        return self.k, copy.deepcopy(s, shared), self.ref.copy(), self.receipt


def step(a, env, ref, limits, u):
    stride, lo, hi = limits
    assert abs(u).max() <= .8
    before = len(a.events)
    _, _, done, cap, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
    assert not cap
    receipt = any(e['kind'] == 'legal_return' and e['side'] == 1 for e in a.events[before:])
    return np.clip(ref+stride*u, lo, hi), receipt, done


def observe(a, sensor, camera, k, ref, receipt):
    q = a.joints.copy()
    _, x, *_ = sensor.step(k, camera, q)
    return [receipt, None if x is None else x.tolist(), q[:5].tolist(), ref[:5].tolist()]


def prefix(case, a, res, env, roi, ready):
    _, j, start, _, _, _, point, _ = case
    camera, rig, *limits = res
    a.launch(point['shot'], card=point['card'])
    a.partner.reset(seed=point['card']['seed'])
    sensor = roi.observer(rig, a.control_dt, False, camera)
    ref = np.array(ready)
    receipt = False
    cut = start-14
    for k in range(cut):
        assert observe(a, sensor, camera, k, ref, receipt) == point['obs'][k]
        ref, receipt, done = step(a, env, ref, limits, np.asarray(point['actions'][k]))
        assert not done
    assert len(a.partner.requests) == j
    return Snapshot(a, sensor, cut, ref, receipt)


def responsive(case, a, res, env, build, saved, mode):
    i, j, start, at, _, _, point, _ = case
    camera, _, *limits = res
    begin, sensor, ref, receipt = saved.restore(a)
    obs, actions = [], []
    player = None
    for k in range(begin, start+200):
        sample = observe(a, sensor, camera, k, ref, receipt)
        if k <= start:
            assert sample == point['obs'][k], (i, k, sample)
        if k < start:
            u = np.array(point['actions'][k])
        else:
            if player is None:
                player = build(ref, sample[1], mode)
            obs.append(sample)
            rate = player.command(sample[1], np.array(sample[2]), ref[:5])
            actions.append(rate.tolist())
            u = np.r_[rate, 0.]
        ref, receipt, done = step(a, env, ref, limits, u)
        if done or (receipt and k >= at):
            break
    else:
        raise ValueError('unresolved exchange')
    return dict(mode=mode, award=receipt, obs=obs, actions=actions, branch=player.choice.branch,
                read=player.choice.read, dx=player.dx, first=player.first,
                events=[e for e in a.events if e['step'] >= start])


def panel(case, a, res, env, roi, far, ready, build, held, files):
    i, j, start = case[:3]
    path = ROOT/f'panel_{i}.json.gz'
    assert not path.exists()
    before = cpu()
    saved = prefix(case, a, res, env, roi, ready)
    rows = []
    for mm in ((0, 20, -15) if i == 4 else (0, 20))+CHANGES:
        for alt in (False, True):
            draw = capture.alternate(far.Q.S.draw, j) if alt else far.Q.S.draw
            trials = {}
            for role in ROLES:
                requests = []
                with patch.object(far.Q.S, 'draw', change(draw, j, mm, requests)):
                    r = responsive(case, a, res, env, build, saved, role)
                assert len(requests) == 1
                if role == 'unchanged' and mm not in CHANGES:
                    previous = held[i, alt, mm]
                    for field in ('obs', 'actions', 'events', 'award'):
                        assert previous[field] == json.loads(json.dumps(r[field])), (i, alt, mm, field)
                trials[role] = r
                if not mm:
                    break
            rows.append(dict(i=i, j=j, start=start, mm=mm, alt=alt, request=requests[0], trials=trials))
            print(i, mm, int(alt), [int(r['award']) for r in trials.values()],
                  round(cpu(), 2), flush=True)
    study.save(path, dict(rows=rows, pins=pins(files), cpu=cpu()-before, total=cpu()))


def run(starts):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import intercept_games as motor
    files = set()
    cases, build, held = teach(files)
    stock = motor.game.game.cap.opening
    ready = read(native.source.smooth.GAME)['ready']
    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        a, res = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for i in starts:
                panel(cases[i], a, res, env, roi, far, ready, build, held, files)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run([int(x) for x in sys.argv[1:]] or [4, 8, 2])
