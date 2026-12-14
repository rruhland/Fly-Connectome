"""Closed-loop compact wrist simulation. Run one profile per process."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import json

import numpy as np

from .compact_view import compact_axes

ROOT = Path("artifacts/cl006_compact_drop")
PLAN = ROOT / "protocol.json"


def consecutive(indices):
    total = 0
    for i in indices:
        if i != total + 1:
            break
        total += 1
    return total


def setup(study, limits, role):
    from scripts.experimental.tt29_vision import Lens
    from scripts.experimental.tt1050_wrist import Registration
    from scripts.experimental.tt24_bounce import _camera_axes
    from scripts.experimental.tt1060_bounce_world import CENTER
    from scripts.experimental.tt4_transfer_trial import _read

    # Public intrinsics, arm survey and lens transform from the compact drawing.
    survey = study.E.T.F
    cam = survey.audit.survey(_read(survey.ROOT / 'survey.json'))
    axes = compact_axes([-.055, -.13, -1.], [.43, .90, 0.])
    cam = replace(cam.remount([.006, .054, -.035], axes), lens=Lens(384, 288, 124.))
    m = study.actor(cam, np.array(limits), 'table' if role == 'hybrid' else role)
    m.calibration = Registration()
    eye = np.array([-.55, -1.45, 1.62])
    left = Lens(384, 288, 39.).at(eye, _camera_axes(eye, CENTER + (0., 0., .125)))
    m.begin('bounce')
    return m, left


def public_step(actor, left, q, ref, pair):
    from scripts.experimental.tt1061_wrist_bounce import hybrid, monocular
    def sight(row):
        return None if row is None else SimpleNamespace(center=np.array(row[:2]), radius=row[2])
    a, b = map(sight, pair)
    cam = actor.nominal.at(q)
    position = hybrid(left, cam, a, b)
    stereo = position is not None
    if not stereo:
        position = monocular(cam, b)
    x = None
    if position is not None and actor.previous is not None:
        x = np.r_[position, (position - actor.previous) * 60]
    actor.previous = position
    return actor.bounce.step(x, q, ref), stereo


def verify(world, tape, guard, audit):
    world.reset(tape['seed'])
    assert not any(x['inside'] for x in audit.shell_vertices(guard, world.arena))
    from scripts.experimental.tt1091_simultaneous_contact import Simultaneous
    check = Simultaneous(world.arena, guard)
    check.geometry()
    with patch.object(world.arena, '_contacts', check.watch):
        for i, u in enumerate(tape['actions']):
            done = world.step(u)
            assert not done or i == tape['ticks'] - 1
    assert world.record() == tape
    proof = check.check(tape)
    assert proof['blade_gripper_m'] > 0
    return proof


def run(profile):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study
    from scripts.experimental import tt1063_bounce_replay as audit
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld, _sight
    from scripts.experimental.tt4_transfer_trial import _write, _read, _hash

    protocol = _read(PLAN)
    physics = protocol['profiles'][profile]
    with longer_neck():
        guard = audit.audit_cad()
    for role in protocol['roles']:
        path = ROOT / f'{profile}-{role}.json.gz'
        if path.exists():
            assert _read(path)['protocol'] == _hash(PLAN)
            continue
        view = 'hybrid' if role == 'hybrid' else 'wrist'
        with longer_neck():
            w = WristWorld(physics=physics, view=view)
        with closing(w):
            actor, left = setup(study, w.limits, role)
            before = actor.bounce.state()
            assert before == dict(e=.8, g=9.81, bias=[0., 0.], trials=0)
            w.reset(protocol['seed'])
            history, rgb = [], sha256()
            for i in range(protocol['cap']):
                frames = w.rgb()
                pair = []
                for name in ('left', 'wrist'):
                    s = None
                    if name in frames:
                        rgb.update(frames[name].tobytes())
                        s = _sight(frames[name])
                    pair.append(None if s is None else [*s.center, float(s.radius)])
                q = w.arena.joints
                ref = w.arena.data.ctrl[w._axes].copy()
                u, stereo = public_step(actor, left, q, ref, pair)
                history.append([q.tolist(), ref.tolist(), pair, stereo])
                if w.step(u):
                    break
            tape = w.record()
            limits = np.asarray(w.limits).tolist()
        with longer_neck():
            other = WristWorld(physics=physics, view=view)
        with closing(other):
            proof = verify(other, tape, guard, audit)
        control, lens = setup(study, limits, role)
        for row, actual in zip(history, tape['actions'], strict=True):
            q, ref, pair, stereo = row
            pred, mode = public_step(control, lens, np.array(q), np.array(ref), pair)
            assert mode == stereo and pred.tolist() == actual
        assert actor.bounce.state() == control.bounce.state()
        _write(path, dict(protocol=_hash(PLAN), role=role, trial=tape, proof=proof,
                          history=history, limits=limits, before=before, final=actor.bounce.state(),
                          delay=actor.bounce.delay, rgb=rgb.hexdigest()))
        print(profile, role, tape['ticks'], tape['reason'], tape['score'], flush=True)


def summarize():
    from .response_screen import read
    protocol = read(PLAN)
    rows = []
    for name in protocol['profiles']:
        for role in protocol['roles']:
            path = ROOT / f'{name}-{role}.json.gz'
            d = read(path)
            assert d['protocol'] == sha256(PLAN.read_bytes()).hexdigest()
            t, proof, h = d['trial'], d['proof'], d['history']
            assert t['seed'] == protocol['seed'] and t['ticks'] == len(h)
            assert t['reason'] or len(h) == protocol['cap']
            assert all(t['physics'][k] == v for k, v in protocol['profiles'][name].items())
            indices = [j for j, _ in proof['verified']]
            assert indices == [e['index'] for e in t['events'] if e['kind'] == 'bounce']
            first = proof['impacts'][0] if proof['impacts'] else {}
            rows.append(dict(profile=name, role=role, flight_count=consecutive(indices),
                             awards=t['score'], ticks=t['ticks'], reason=t['reason'],
                             collider=t['events'][-1].get('collider'), lead_ms=d['delay']*1000,
                             rise_mm=1000*first['rise'] if 'rise' in first else None,
                             wrist=sum(row[2][1] is not None for row in h),
                             left=sum(row[2][0] is not None for row in h),
                             stereo=sum(row[3] for row in h), clearance_mm=1000*proof['blade_gripper_m']))
    passed = [r['profile'] for r in rows if r['role']=='table' and r['flight_count']>=10]
    return dict(replicate=len(passed)>=3 and 'both' in passed, rows=rows)


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        result = summarize()
        (ROOT/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        for row in result['rows']:
            print(*row.values())
    else:
        run(sys.argv[1])
