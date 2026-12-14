"""Direct public-encoder velocity feedback for the first descending ball."""
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys
from time import process_time

import numpy as np

from . import compact_drop as base, response_screen as screen
from .early_recovery import digest
from .joint_response import Response

ROOT = Path('artifacts/cl016_velocity_feedback')
ROLES = ('ramp','carry','frozen','cold')


class Velocity:
    """An actuator response estimate updated on the most recent observed transition."""
    def __init__(self, role, prior):
        assert role in ROLES
        self.role = role
        self.model = Response() if role in ('ramp','cold') else deepcopy(prior)
        self.model.inverse = np.tile(np.eye(2)/.005**2, (5, 1, 1))
        self.clock = None
        self.q = self.prev = None
        self.log = []

    def command(self, b, q, ref, raw):
        q, ref = q[:5], ref[:5]
        prev = self.q if self.q is not None else q
        if self.prev is not None and self.role in ('carry','cold'):
            self.model.observe(self.prev, prev, ref, q)
        self.prev, self.q = prev.copy(), q.copy()
        if b.last is None:
            return raw
        if self.clock is None:
            self.clock = b.last[0]*60
            self.vertical = b.arm.tangent(b.start)[2]
            self.axis = b.inverse[:, 2]/b.lever
            assert abs(self.vertical@self.axis - 1.) < 1e-6
        if b.t > self.clock+1:
            return raw
        desired = float(b.request[1])/60
        delta = raw[:5]*b.stride
        ramp = delta + (desired-self.vertical@delta)*self.axis
        prediction = float(self.vertical@self.model.predict(prev, q, ref+ramp)[0])
        gain = float(self.vertical@(self.axis*self.model.weights[:, 1]))
        correction = 0.
        if self.role != 'ramp':
            correction = float(np.clip((desired-prediction)*gain/(gain**2+.25), -.1/60, .1/60))
        target = np.clip(ref+ramp+self.axis*correction, b.lo, b.hi)
        u = np.clip((target-ref)/b.stride, -.35, .35)
        self.log.append(dict(t=b.t, desired=desired*60, predicted=prediction*60, gain=gain,
                             correction=correction*60, applied=float(60*self.vertical@(u*b.stride))))
        return np.r_[u, 0.]


def controller(study, limits, role, prior):
    actor, left = base.setup(study, limits, 'table')
    memory = Velocity(role, prior)
    def command(q, ref, pair):
        u, stereo = base.public_step(actor, left, q, ref, pair)
        assert not stereo
        return memory.command(actor.bounce, q, ref, u)
    return memory, command


def replay(study, data, prior):
    memory, control = controller(study, data['limits'], data['role'], prior)
    history, tape = data['history'], data['trial']
    for (q, ref, pair), u in zip(history, tape['actions'], strict=True):
        cmd = control(np.array(q), np.array(ref), pair)
        np.testing.assert_array_equal(cmd, u)
    assert memory.log == data['log']
    np.testing.assert_array_equal(memory.model.weights, data['weights'])


def run_trial(study, w, seed, role, prior, cap=36):
    from scripts.experimental.tt1061_wrist_bounce import _sight
    w.reset(seed)
    limits = np.asarray(w.limits).tolist()
    memory, control = controller(study, w.limits, role, prior)
    history, rgb = [], sha256()
    for _ in range(cap):
        frame = w.rgb()['wrist']
        rgb.update(frame.tobytes())
        s = _sight(frame)
        pair = [None, None if s is None else [*s.center, float(s.radius)]]
        q = w.arena.joints.copy()
        ref = w.arena.data.ctrl[w._axes].copy()
        u = control(q, ref, pair)
        history.append([q.tolist(), ref.tolist(), pair])
        if w.step(u):
            break
    data = dict(role=role, history=history, trial=w.record(), limits=limits, rgb=rgb.hexdigest(),
                log=memory.log, weights=memory.model.weights.tolist())
    replay(study, data, prior)
    return data


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study, tt1063_bounce_replay as audit
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    from scripts.experimental.tt4_transfer_trial import _write
    start = process_time()
    with longer_neck():
        guard = audit.audit_cad()
    prior = screen.source()[0]['carry']
    plan = screen.read(base.PLAN)
    for profile, physics in plan['profiles'].items():
        with longer_neck():
            w = WristWorld(physics=physics, view='wrist')
            other = WristWorld(physics=physics, view='wrist')
        with closing(w), closing(other):
            for role in ROLES:
                data = run_trial(study, w, plan['seed'], role, prior)
                proof = base.verify(other, data['trial'], guard, audit)
                _write(ROOT/f'{profile}-{role}.json.gz', dict(plan=digest(ROOT/'PROTOCOL.md'),
                    profile=profile, prior=prior.weights.tolist(), proof=proof, **data))
                print(profile, role, data['trial']['reason'], proof['verified'][:1],
                      [round(p.get('rise', 0.)*1000, 1) for p in proof['impacts']], flush=True)
    print(process_time()-start)


def first_flight(data):
    proof = data['proof']
    awards = [v[0] for v in proof['verified']]
    tape = data['trial']
    assert awards == [e['index'] for e in tape['events'] if e['kind']=='bounce']
    assert len(awards) == tape['score'] and proof['blade_gripper_m'] > 0
    if not awards or awards[0] != 1:
        return None
    return 1000*proof['impacts'][0]['rise']


def better(error, control, factor, minimum):
    if None in error or None in control:
        return False
    return bool(np.mean(error) <= factor*np.mean(control)
                and sum(a < b for a, b in zip(error, control, strict=True)) >= minimum)


def first_difference(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)


def report():
    plan = screen.read(base.PLAN)
    rows, pins = {}, {}
    roles = ('table','three', *ROLES)
    for p in plan['profiles']:
        samples = {}
        for role in roles:
            path = (ROOT if role in ROLES else base.ROOT)/f'{p}-{role}.json.gz'
            d = screen.read(path)
            assert d['trial']['seed'] == plan['seed']
            if role in ROLES:
                assert d['plan'] == digest(ROOT/'PROTOCOL.md')
                assert d['profile'] == p and d['role'] == role
                assert d['trial']['ticks'] == len(d['history']) <= 36
                assert np.max(np.abs(d['trial']['actions'])) <= .35
            pins[str(path)] = digest(path)
            samples[role] = d
        prefix = samples['carry']['trial']['actions']
        hits = [e['step'] for e in samples['carry']['trial']['events'] if e['kind']=='contact']
        rows[p] = dict(rises={k:first_flight(d) for k,d in samples.items()},
            first_change_vs_carry={k:first_difference(prefix, d['trial']['actions'])
                                   for k, d in samples.items() if k != 'carry'},
            first_contact=hits[0] if hits else None)
    errors = {k:[None if r['rises'][k] is None else abs(r['rises'][k]-120.)
                 for r in rows.values()] for k in roles}
    advance = {k:all(better(errors[k], errors[v], .8, 3) for v in ('table','three')) for k in ROLES}
    adaptive = all(better(errors['carry'], errors[k], .9, 3) for k in ('frozen','cold','ramp'))
    return dict(rows=rows, mae={k:None if None in e else float(np.mean(e)) for k,e in errors.items()},
                advance=advance, adaptive=adaptive, pins=pins)


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        results = report()
        (ROOT/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
        print(results['advance'], results['adaptive'],results['mae'])
    elif sys.argv[1] == 'run':
        run()
