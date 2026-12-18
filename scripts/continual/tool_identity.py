"""CL479. Conditional reuse of a tool lesson after an unobserved replacement."""
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from . import tool_coordinates as motor, mount_view
from .tool_coordinates import trial, test

ROOT = Path('artifacts/cl479_tool_identity')
ROLES = ('conditional', 'carry', 'visual', 'frozen', 'hold')
MOUNTS = (.11, -.052, -.11, .037)


class Case(test.Changed):
    def start(self):
        if self.release:
            return (.005, .007, .241), (-.010, -.006, 0.)
        return (-.004, -.005, .231), (.008, .007, 0.)

    def condition(self):
        if self.release:
            return dict(paddle_mass=1.32, gain=.94, mass=.97, delay_steps=3,
                        drag=1.15, damping=1.13, friction=.95), 1
        return dict(paddle_mass=1.18, gain=1.03, mass=1.06, delay_steps=1,
                    drag=.9, damping=.97, friction=1.07), 1


def combine(last, current):
    if current is None or abs(current)>=8.:
        return 0., 0.
    if last is None:
        return current, 0.
    a, b = .75**2, .4**2
    density = np.exp(-.5*(current-last)**2/(a+b))/np.sqrt(2*np.pi*(a+b))
    prob = float(density/(density+1./16))
    return float(current + prob*b*(last-current)/(a+b)), prob


def read(image, lens, encoder, arm):
    sight = mount_view.measure(image, lens, encoder, arm)
    visual = sight[0] if sight and abs(sight[0])<8. else None
    return visual, (None if sight is None else sight[1])


def build(role, last, visual):
    if role=='hold':
        return lambda x, q: np.zeros(5)
    pooled, _ = combine(last, visual)
    value = dict(conditional=pooled, frozen=pooled, carry=last, visual=visual)[role]
    return motor.build('frozen' if role=='frozen' else 'online', value)


def run(slot):
    sys.setrecursionlimit(6000)
    start = process_time()
    from scripts.experimental import tt19_so101 as body, tt1063_bounce_replay as audit
    from scripts.experimental import tt1091_simultaneous_contact as witness
    from . import achieved_drop as base
    profile = Path(os.environ['WRIST_PROFILE'])
    files = {ROOT/'PROTOCOL.md', Path(__file__), test.snapshot.ROOT/'table.npz',
             test.snapshot.ROOT/'checkpoint.json', Path(test.vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (test, motor, trial, mount_view, trial.table, trial.table.job.geometry,
                 trial.table.data, trial.table.data.optical, trial.table.data.optical.sensor, trial.table.old,
                 test.snapshot, test.snapshot.body, test.snapshot.achieved_motion, test.snapshot.reciprocal,
                 test.snapshot.reciprocal.body, test.interface, test.interface.pulses, test.interface.pulses.sensor,
                 test.vision, test.vision.vision, test.vision.vision.fast_white, test.sim, test.sim.design,
                 test.trials, test.sim.drop_views, base, base.w.world, base.w.venue, body, audit, witness))
    pair = slot//2
    last = trial.donor(pair+1, files)
    case = Case('0000', pair, 32847900+pair)
    rig = ('high','shifted')[pair]
    twist = MOUNTS[slot]
    with ExitStack() as stack:
        with patch.object(body, '_BLADE_TWIST', body._BLADE_TWIST+twist):
            a, b, guard = test.trials.worlds(stack, base, case, profile, rig)
        a.reset(case.seed)
        image = a.rgb()['left']
        enc = test.interface.pulses.sensor.encoder(a.arena.joints[:5].copy())
        visual, loss = read(image, a._lenses['left'], enc, test.snapshot.restore().arm)
        pooled, prob = combine(last, visual)
        survey = dict(last=last, visual=visual, residual=loss, pooled=pooled, probability=prob,
                      image_sha256=sha256(image.tobytes()).hexdigest())
        print(slot, survey, flush=True)
        pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
        for role in ROLES:
            cameras = test.vision.Cameras(a, 'aligned')
            with patch.object(test.sim, 'observe', cameras.observe):
                player = cameras.wrap(SimpleNamespace(step=build(role, last, visual)))
                d = test.sim.evaluate(a, b, guard, case, player, build(role, last, visual), cap=360)
            del d['pair_sha256']
            d.update(capture_sha256=cameras.hash.hexdigest(), captures=cameras.samples)
            print(slot, role, d['stats']['credited'], d['stats']['ticks'], d['tape']['reason'], flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz', dict(case=asdict(case), record=d, role=role, pins=pins,
                 profile_sha256=base.digest(profile), rig=rig, twist=float(np.rad2deg(twist)),
                 survey=survey, release=case.start(), condition=case.condition(), cpu=process_time()-start))
            start = process_time()


if __name__ == '__main__':
    run(int(sys.argv[1]))
