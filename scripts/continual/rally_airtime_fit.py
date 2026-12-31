"""CL1957. Training by physical practice with an elbow near its stop."""
from pathlib import Path
import sys

import numpy as np

from . import rally_airtime_trials as trial
from .rally_airtime_trials import control, native, paths, source, ROOT, TRIALS

PLAN = ROOT/'FIT.md'
LOCK = '3cf8f4f4e529feec933befa89a511b85748b0e937da6abc4e49f4345947b0546'
FIT = ROOT/'fit.json.gz'
SIZES = {f's{round(100*s)}v{round(100*v)}': (s, v)
         for s in (.26, .42, .58, .74) for v in (0., .5, 1.)}


def adjust(arm, shift, bank, f, ref, limits):
    index, weight = control.memory.address(bank[0], f)
    code = weight@bank[1][index]
    q = ref+code[:5]
    pose, jac = arm.pose(q)[0], arm.tangent(q)
    sign = np.sign(pose[4])
    n, turn = sign*pose[3:], sign*jac[3:]
    z = np.zeros((1, 12))
    z[0, 10] = code[10]/6.
    pos, incoming, _ = control.target(f, z)
    gap = pos[0]-pose[:3]-shift
    speed = 60.*(n@jac[:3]-gap@turn)
    impulse = max(4., 1.89*speed@code[5:10]-1.79*n@incoming[0])
    tangent = (np.eye(3)-np.outer(n, n))/impulse
    # Prefer wrist and shoulder if the elbow cannot follow a negative increment.
    stiffness = 10.+240.*np.clip(1.-(q[2]-limits[1, 2]-.08)/.08, 0., 1.)
    regularizer = np.diag([10., 10., stiffness, 10., 10.])
    design = np.vstack((jac[:3]/.018, n@jac[:3]/.004, turn/.008, regularizer))
    rhs = np.vstack((np.zeros((4, 3)), tangent/.008, np.zeros((5, 3))))
    tilt = np.linalg.lstsq(design, rhs, rcond=None)[0]
    face = n+1.79*incoming[0]@turn@tilt
    speed[2] *= 10./stiffness
    velocity = np.outer(speed, face)/(1.89*(speed@speed+4.))
    t = max(7., 60.*f[2]+code[10])
    return control.Drive(float(t), tilt, velocity)


def write(motor, tape, step, size):
    amplitude, scale = size
    drive = control.Drive(motor.clock, motor.tilt, motor.speed*scale)
    return drive.write(tape, step, (0., -amplitude, amplitude))


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert source.digest(PLAN) == LOCK and not FIT.exists()
    old = source.read(TRIALS)
    assert all(source.digest(p) == d for p, d in old['pins'].items())
    files = {PLAN, TRIALS, Path(__file__), *map(Path, old['pins'])}
    rows = []
    arm, shift, bank = body.Arm(), np.load(paths.SHIFT)['shift'], (*source.bank(), None)
    with paths.court(files) as data:
        env = native.Court(data, files)
        for (i, case), row in zip(trial.cases(909, files), old['rows'], strict=True):
            s, p, tick, j, r, h = case
            assert (i, j, tick) == (row['i'], row['j'], row['at'])
            f, ref = np.array(row['f']), np.array(row['ref'])
            assert not row['revision']['changed']
            motor = adjust(arm, shift, bank, f, ref, env.limits)
            base = np.array(row['branches']['base']['tape'])
            tapes = np.stack([write(motor, base, env.limits[0], z) for z in SIZES.values()])
            assert np.all(tapes[:, :4] == base[None, :4])
            branches = env.trials(s, tapes)
            rows.append(dict(i=i, j=j, branches=dict(zip(SIZES, branches, strict=True))))
            if len(rows) % 8 == 0:
                print(len(rows), env.checked, paths.cpu(), flush=True)
        paths.save(FIT, files, rows=rows, checked=env.checked)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
