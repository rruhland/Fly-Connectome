"""CL474. Transfer one public contact measurement into a new game."""
from contextlib import ExitStack
from dataclasses import asdict
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from . import single_lesson_trials as table, six_seconds as test

ROOT = Path('artifacts/cl474_table_mount')
ROLES = ('carry', 'none', 'sign', 'wrong', 'hold')


class Mirror(test.Changed):
    def start(self):
        return (.008, .006, .24), (.012, .006, 0.)


def donor(slot, files):
    arm = test.snapshot.restore().arm
    rows = table.load(table.ROOT/f'live-{slot}.json.gz', files)['rows']
    first = rows[0]
    # No teacher, player internals or award enter this readout.
    req = first['req']
    t = req['tick']
    hist = first['obs'][t:t+round(req['clock'])+12]
    shift = table.old.load_shift()
    files.add(table.old.forecast.optics.gap.DATA)
    outgoing = table.data.measure(arm, shift, hist)
    if outgoing is None:
        return None
    time = table.data.optical.observation(arm, shift, hist)['t']
    i = int(time)
    j, x = next((j, row[1]) for j, row in reversed(list(enumerate(hist[:i+1])))
                if row[1] is not None and row[1][4] < -.85)
    incoming = table.data.optical.sensor.flight(x[3:], (time-j)/60)
    q = np.asarray(hist[i][2]) + (time-i)*np.subtract(hist[i+1][2], hist[i][2])
    return float(np.rad2deg(table.job.geometry.angle(arm, q, outgoing-incoming)))


def build(role, measured):
    if role == 'hold':
        return lambda x, q: np.zeros(5)
    v = measured or 0.
    angle = dict(carry=v, none=None, sign=3.*np.sign(v), wrong=-v)[role]
    return test.interface.Limited(test.snapshot.restore(angle, slow=True), False).step


def run(slot):
    sys.setrecursionlimit(6000)
    start = process_time()
    from scripts.experimental import tt19_so101 as body, tt1063_bounce_replay as audit
    from scripts.experimental import tt1091_simultaneous_contact as witness
    from . import achieved_drop as base
    profile = Path(os.environ['WRIST_PROFILE'])
    files = {ROOT/'PROTOCOL.md', Path(__file__), test.snapshot.ROOT/'table.npz',
             test.snapshot.ROOT/'checkpoint.json', Path(test.vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (test, table, table.job, table.job.geometry, table.data,
                 table.data.optical, table.data.optical.sensor, table.old, test.snapshot, test.snapshot.body,
                 test.snapshot.achieved_motion, test.snapshot.reciprocal, test.snapshot.reciprocal.body,
                 test.snapshot.mount_view, test.interface, test.interface.pulses, test.interface.pulses.sensor,
                 test.vision, test.vision.vision, test.vision.vision.fast_white, test.sim, test.sim.design,
                 test.trials, test.sim.drop_views, base, base.w.world, base.w.venue, body, audit, witness))
    measured = donor(slot, files)
    pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
    case = Mirror('0000', 0, 32847400)
    twist = table.ANGLES[slot]
    print(slot, 'estimate', measured, flush=True)
    with ExitStack() as stack:
        with patch.object(body, '_BLADE_TWIST', body._BLADE_TWIST+twist):
            a, b, guard = test.trials.worlds(stack, base, case, profile, 'shifted')
        for role in ROLES:
            cameras = test.vision.Cameras(a, 'aligned')
            with patch.object(test.sim, 'observe', cameras.observe):
                player = cameras.wrap(SimpleNamespace(step=build(role, measured)))
                d = test.sim.evaluate(a, b, guard, case, player, build(role, measured), cap=360)
            del d['pair_sha256']
            d.update(capture_sha256=cameras.hash.hexdigest(), captures=cameras.samples)
            print(slot, role, d['stats']['credited'], d['stats']['ticks'], d['tape']['reason'], flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz', dict(case=asdict(case), record=d, role=role, pins=pins,
                 profile_sha256=base.digest(profile), rig='shifted', twist=float(np.rad2deg(twist)),
                 measured=measured, release=case.start(), condition=case.condition(), cpu=process_time()-start))
            start = process_time()


if __name__ == '__main__':
    run(int(sys.argv[1]))
