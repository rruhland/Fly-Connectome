"""CL1951. Learn a family of inside-out drives from optical practice."""
from pathlib import Path
import numpy as np

from .high_window_paths import ROOT, SHIFT, TRAJECTORIES, read
from .high_window_geometry import SPEED

BANK = ROOT / 'motor.npz'


def solve(arm, shift, limits, f):
    """All fitting happens in practice. The player receives only paired keys and codes."""
    lo, hi = limits[1:]
    side = np.sign(f[:, :1])
    init = np.column_stack((side*1.60, -.12+side*0., -.96+side*0., .08+side*0., -.74+side*1.14))
    default = np.column_stack((-side*.040, -.011+side*0., -.021+side*0., -.027+side*0., side*0.))
    scale = np.array([.45, .45, .55, .45, .55, .020, .020, .022, .025, .030, 6., .12, .35, .27])

    def residual(z, report=False):
        repeat = len(z)//len(f)
        features = np.repeat(f, repeat, axis=0)
        sign = np.repeat(side, repeat, axis=0)
        q0 = np.repeat(init, repeat, axis=0)
        v0 = np.repeat(default, repeat, axis=0)
        y = scale*z
        q = q0+y[:, :5]
        v = v0+y[:, 5:10]
        t = (y[:, 10:11]-3.)/60.
        dt = .612+y[:, 11:12]
        x = np.column_stack((features[:, 0], np.full(len(z), -1.53), features[:, 1]))
        vin = features[:, 3:]
        a = [0., 0., -9.81]-.13*np.linalg.norm(vin, axis=1)[:, None]*vin
        x += t*(vin+.5*t*a)
        inbound = vin+t*a
        pose, ahead = np.split(arm.pose(np.vstack((q, q+.01*v))), 2)
        face = np.sign(pose[:, 4:5])
        n = pose[:, 3:]*face
        center = pose[:, :3]+shift
        gap = x-center
        depth = np.sum(gap*n, axis=1, keepdims=True)
        radius = np.linalg.norm(gap-depth*n, axis=1, keepdims=True)
        vel = (ahead-pose)*6000.
        # Rigid patch velocity along the face normal.
        drive = np.sum(n*vel[:, :3]-gap*vel[:, 3:]*face, axis=1, keepdims=True)
        out = .90*inbound+n*(1.80*drive-1.78*np.sum(inbound*n, axis=1, keepdims=True))
        travel = -np.expm1(-.54*dt)/.54
        target = np.column_stack((-.20*sign+y[:, 12:13], .60+y[:, 13:14], .78+9.81*(dt-travel)/.54))
        desired = (target-x)/travel
        poses = np.column_stack((q-3.5*v, q+2.*v))
        excess = poses-np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        speeds = v-np.clip(v, -SPEED, SPEED)
        # Encourage a single posture family, keeping room for pan reversal.
        e = np.column_stack(((depth-.026)/.0015, radius/.045,
                             np.maximum(0., radius-.052)/.009, (out-desired)/.18,
                             excess/.005, speeds/.001, .56*z, .30*z[:, 5:10]))
        if report:
            return np.column_stack((q, v, t*60., dt, y[:, 12:14], radius, drive, out, (e**2).sum(axis=1)))
        return e

    z, eye = np.zeros((len(f), len(scale))), np.eye(len(scale))
    damping = np.full((len(z), 1, 1), 3.)
    for _ in range(24):
        e = residual(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, len(scale))
        j = (residual(probes).reshape(len(z), len(scale), -1)-e[:, None])/.0001
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step, -1., 1.)
        better = (residual(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return residual(z, True)


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    z = read(TRAJECTORIES)
    f = np.asarray([m['f'] for m in z['rows'] if m['panel'] == 909])
    f = f[abs(f[:, 0]) > .095]
    rng = np.random.default_rng(1951)
    keys = np.repeat(f, 32, axis=0)
    keys += rng.normal(size=keys.shape)*[.048, .04, .019, .16, .14, .35]
    keys[::32] = f
    keys = keys[(abs(keys[:, 0]) > .08) & (abs(keys[:, 0]) < .46)]
    keys = np.vstack((keys, keys*[-1, 1, 1, -1, 1, 1]))
    arm, shift = body.Arm(), np.load(SHIFT)['shift']
    codes = np.vstack([solve(arm, shift, np.asarray(z['limits']), a) for a in np.array_split(keys, 10)])
    print(len(keys), np.round(np.percentile(codes[:, 14:], (10, 50, 90), axis=0), 3))
    with BANK.open('xb') as stream:
        np.savez_compressed(stream, keys=keys, codes=codes)


if __name__ == '__main__':
    run()
