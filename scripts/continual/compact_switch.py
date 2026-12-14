"""CL017. First-drop replication under matched condition switches in simulation."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import compact_drop as base, velocity_feedback as feedback
from .early_recovery import digest
from .response_screen import read

ROOT = Path('artifacts/cl017_compact_switch')
PLAN = ROOT/'protocol.json'


def policy(study, limits, role):
    mode = dict(table='table', three='three', ramp='table', static='frozen')[role]
    actor, left = base.setup(study, limits, mode)
    assert actor.bounce.state() == dict(e=.8, g=9.81, bias=[0., 0.], trials=0)
    ramp = feedback.Velocity('ramp', None) if role in ('ramp','static') else None
    def command(q, ref, sight):
        raw, stereo = base.public_step(actor, left, q, ref, [None, sight])
        assert not stereo
        return raw if ramp is None else ramp.command(actor.bounce, q, ref, raw)
    return actor, command, ramp


def reissue(study, data):
    actor, command, ramp = policy(study, data['limits'], data['role'])
    for (q, ref, sight), u in zip(data['history'], data['trial']['actions'], strict=True):
        np.testing.assert_array_equal(command(np.array(q), np.array(ref), sight), u)
    assert data['final'] == actor.bounce.state()
    assert data['log'] == (ramp.log if ramp else [])


def play(study, world, seed, cap, role):
    from scripts.experimental.tt1061_wrist_bounce import _sight
    world.reset(seed)
    actor, command, ramp = policy(study, world.limits, role)
    history, rgb = [], sha256()
    for _ in range(cap):
        image = world.rgb()['wrist']
        rgb.update(image.tobytes())
        s = _sight(image)
        sight = None if s is None else [*s.center, float(s.radius)]
        q = world.arena.joints.copy()
        ref = world.arena.data.ctrl[world._axes].copy()
        history.append((q.tolist(), ref.tolist(), sight))
        if world.step(command(q, ref, sight)):
            break
    return dict(role=role, history=history, trial=world.record(), rgb=rgb.hexdigest(),
                final=actor.bounce.state(), log=ramp.log if ramp else [],
                limits=np.array(world.limits).tolist(), plan=digest(PLAN))


def run(slot):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2380_wrist_timing as study, tt1063_bounce_replay as audit
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    from scripts.experimental.tt4_transfer_trial import _write

    start = process_time()
    protocol = read(PLAN)
    seed, shift = protocol['jobs'][slot]
    with longer_neck():
        guard = audit.audit_cad()
    for panel, physics in (('native', {}), ('shift', shift)):
        with longer_neck():
            w = WristWorld(physics=physics, view='wrist')
            other = WristWorld(physics=physics, view='wrist')
        with closing(w), closing(other):
            for role in protocol['roles']:
                path = ROOT/f'{panel}-{slot}-{role}.json.gz'
                if path.exists():
                    data = read(path)
                    assert data['plan'] == digest(PLAN)
                else:
                    data = play(study, w, seed, protocol['cap'], role)
                reissue(study, data)
                proof = base.verify(other, data['trial'], guard, audit)
                if path.exists():
                    assert read(path)['proof']['impacts'] == proof['impacts']
                else:
                    _write(path, dict(proof=proof, **data))
                print(panel, slot, role, data['trial']['score'], data['trial']['reason'],
                      round(process_time()-start, 2), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]))
