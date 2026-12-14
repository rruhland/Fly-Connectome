"""CL015 first contact diagnosis. The perfect sensor is an isolated referee experiment."""
from contextlib import closing
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import compact_drop as base
from .response_screen import read
from .early_recovery import digest

ROOT = Path('artifacts/cl015_first_contact')


def material_velocity(normal, offset, twist):
    point = offset-normal*(normal@offset-.006)
    return twist[3:] + np.cross(twist[:3], point)


def capture(world, actor, left, archive, ideal=False):
    import mujoco
    a = world.arena
    b = actor.bounce
    world.reset(archive['trial']['seed'])
    blade, ball = a._racket_ids[1], a._geom_ids['ball']
    original = a._contacts
    contacts, samples = [], []

    def watch(incoming):
        idx = len(a.events)
        original(incoming)
        for event in a.events[idx:]:
            if event['kind'] != 'contact':
                continue
            n = a.data.geom_xmat[blade].reshape(3, 3)[:, 2]
            n = n*np.sign(n[2])
            delta = a.data.geom_xpos[ball]-a.data.geom_xpos[blade]
            twist = np.zeros(6)
            mujoco.mj_objectVelocity(a.model, a.data, mujoco.mjtObj.mjOBJ_GEOM, blade, twist, 0)
            velocity = material_velocity(n, delta, twist)
            contacts.append(dict(step=event['step'], tick=event['time']*60,
                                 radius_mm=1000*np.linalg.norm(np.cross(n, delta)),
                                 center_velocity=twist[3:].tolist(), velocity=velocity.tolist(),
                                 normal=n.tolist(), normal_speed=float(velocity@n),
                                 incoming=event['incoming'], ball=event['impact'], center=event['center']))

    with patch.object(a, '_contacts', watch):
        for tick, (stored_q, stored_ref, pair, stereo) in enumerate(archive['history']):
            q, ref = a.joints.copy(), a.data.ctrl[world._axes].copy()
            p = a.ball.copy()
            if ideal:
                # Offline diagnostic only. Frozen response before any feedback
                # from the first hit. Hold through the first apex after tick 15.
                if tick >= 16:
                    world.step(np.zeros(6))
                    if tick == 35:
                        break
                    continue
                sight = None if pair[1] is None else p
                x = None
                if sight is not None and actor.previous is not None:
                    x = np.r_[sight, (sight-actor.previous)*60]
                actor.previous = sight
                u = b.step(x, q, ref)
                assert b.trials == 0
            else:
                np.testing.assert_array_equal(q, stored_q)
                np.testing.assert_array_equal(ref, stored_ref)
                u, mode = base.public_step(actor, left, q, ref, pair)
                assert mode == stereo
                np.testing.assert_array_equal(u, archive['trial']['actions'][tick])
            sight = actor.previous
            target = ref[:5]+b.stride*u[:5]
            poses = np.vstack([b.arm.pose(position)[0] for position in (q[:5], ref[:5], target)])
            stroke = None
            if b.last is not None:
                at, point, tilt, speed, aim = b.last
                stroke = dict(at=at*60, point=point.tolist(), tilt=tilt.tolist(), speed=speed,
                              requested=float(np.clip((aim-b.e*speed)/(1+b.e), b.lower, .38)))
            samples.append(dict(tick=tick, stroke=stroke, q=q.tolist(), reference=ref.tolist(),
                                position=p.tolist(), sight=None if sight is None else sight.tolist(),
                                error_mm=None if sight is None else ((sight-p)*1000).tolist(),
                                estimated_z=float(poses[0, 2]), reference_z=float(poses[1, 2]),
                                target_z=float(poses[2, 2]), rate=u.tolist()))
            if world.step(u):
                break
    tape = world.record()
    if not ideal:
        assert tape == archive['trial']
        assert b.state() == archive['final']
    assert b.delay == archive['delay'] and contacts and contacts[0]['step'] < 16
    return dict(samples=samples, contacts=contacts, tape=tape)


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study, tt1063_bounce_replay as audit
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    from scripts.experimental.tt4_transfer_trial import _write

    start = process_time()
    plan = read(base.PLAN)
    with longer_neck():
        guard = audit.audit_cad()
    for profile, physics in plan['profiles'].items():
        for role in ('table','three','hybrid','frozen'):
            path = base.ROOT/f'{profile}-{role}.json.gz'
            data = read(path)
            assert data['protocol'] == digest(base.PLAN)
            view = data['trial']['view']
            with longer_neck():
                w = WristWorld(physics=physics, view=view)
            with closing(w):
                for ideal in ([False, True] if role in ('three','table') else [False]):
                    actor, left = base.setup(study, w.limits, role)
                    row = capture(w, actor, left, data, ideal)
                    if ideal:
                        with longer_neck():
                            other = WristWorld(physics=physics, view=view)
                        with closing(other):
                            proof = base.verify(other, row['tape'], guard, audit)
                    else:
                        proof = data['proof']
                    name = role+('_ideal' if ideal else '')
                    out = ROOT/f'{profile}-{name}.json.gz'
                    _write(out, dict(plan=digest(ROOT/'PROTOCOL.md'), source=digest(path),
                        profile=profile, role=name, proof=proof, **row))
                    print(profile, name, round(proof['impacts'][0]['rise']*1000, 1),
                          round(row['contacts'][0]['normal_speed'], 3), flush=True)
    print(process_time()-start)


def analyze(data):
    samples, hits = data['samples'], data['contacts']
    impact = hits[0]
    onset = next(r for r in samples if r['stroke'])
    seen = [r for r in samples[:impact['step']] if r['sight'] is not None]
    last = samples[impact['step']-1]
    point = onset['stroke']['point']
    rise = data['proof']['impacts'][0]['rise']
    assert np.isclose(impact['tick']/60, data['proof']['impacts'][0]['start'])
    assert data['proof']['verified'][0][0] == 1
    assert np.allclose(impact['normal_speed'], np.dot(impact['velocity'], impact['normal']))
    return dict(first_sight=seen[0]['tick'], first_request=onset['tick'],
                median_position_mm=float(np.median([np.linalg.norm(s['error_mm']) for s in seen])),
                aim_error_mm=1000*float(np.linalg.norm(np.subtract(point, impact['ball'][:2]))),
                early_by_ms=(impact['tick']-onset['stroke']['at'])*1000/60,
                commanded_step_mm=1000*(onset['target_z']-onset['reference_z']),
                achieved_step_mm=1000*(samples[onset['tick']+1]['estimated_z']-onset['estimated_z']),
                requested=last['stroke']['requested'], achieved=impact['normal_speed'],
                first_rise_mm=rise*1000, first_radii_mm=[r['radius_mm'] for r in hits[:3]],
                reason=data['tape']['reason'], clearance_mm=1000*data['proof']['blade_gripper_m'])


def report():
    plan = read(base.PLAN)
    rows, optical, timing, pins = {}, [], [], {}
    for profile in plan['profiles']:
        entries = {}
        for role in ('table','three','hybrid','frozen','table_ideal','three_ideal'):
            path = ROOT/f'{profile}-{role}.json.gz'
            original = base.ROOT/f"{profile}-{role.split('_')[0]}.json.gz"
            data, old = read(path), read(original)
            assert data['source'] == digest(original) and data['plan'] == digest(ROOT/'PROTOCOL.md')
            if role.endswith('_ideal'):
                assert all((r['sight'] is None) == (h[2][1] is None)
                           for r, h in zip(data['samples'], old['history']))
                assert all(r['sight'] is None or r['sight'] == r['position'] for r in data['samples'])
            else:
                assert data['tape'] == old['trial']
                assert [r['rate'] for r in data['samples']] == data['tape']['actions']
            pins[str(path)] = digest(path)
            entries[role] = analyze(data)
        rows[profile] = entries
        err = {k: abs(v['first_rise_mm']-120.) for k, v in entries.items()}
        optical.append(err['table']-err['table_ideal'])
        timing.append(err['table_ideal']-err['three_ideal'])
        assert entries['table_ideal']['commanded_step_mm'] != entries['three_ideal']['commanded_step_mm']
    return dict(rows=rows, optical_mm=optical, timing_mm=timing,
                optical_material=sum(v >= 20 for v in optical) >= 3,
                timing_material=sum(v > 20 for v in timing) >= 3, pins=pins)


if __name__ == '__main__':
    if sys.argv[1] == 'report':
        result = report()
        (ROOT/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(result['optical_mm'], result['timing_mm'])
    elif sys.argv[1] == 'capture':
        run()
