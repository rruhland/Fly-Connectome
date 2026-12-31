"""CL1940. Fit a connected family of approximate optical endpoints on practice."""
from pathlib import Path
import numpy as np

from . import posture_reserve as policy
from .stroke_phase_native import TRAIN, SHIFT, read

ROOT = Path('artifacts/cl1940_posture_reserve')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '2a898b8024ee430ea108aebcc31ecf5ef2040bc86f21f5fadf178d0602315e4f'
BANK = ROOT/'bank.npz'


def practice():
    forecasts = [req['choice']['f'] for g in read(TRAIN)['games'] for req in g['requests'][1:]]
    low = np.asarray([f for f in forecasts if policy.low(f)])
    rng = np.random.default_rng(1940)
    keys = np.repeat(low, 36, axis=0)
    keys += rng.normal(size=keys.shape)*[.045, .028, .014, .16, .18, .23]
    keys[::36] = low
    return np.vstack((keys, keys*[-1, 1, 1, -1, 1, 1]))


def solve(arm, shift, limits, keys):
    from .early_reach import sink
    sign = np.sign(keys[:, :1])
    init = [0., -.95, -.25, 1.53, -.72]+sign*[1.20, 0., 0., 0., 1.04]
    ready = [0., -1.28, -.86, 1.58, -.72]+sign*[.31, 0., 0., 0., .22]
    scale = np.array([.35, .55, .55, .32, .35, .046, .032, .029, .048, .031, 4., .18])
    lo, hi = limits[1:]

    def residual(z, output=False):
        repeat = len(z)//len(keys)
        f = np.repeat(keys, repeat, axis=0)
        home = np.repeat(ready, repeat, axis=0)
        bias = np.repeat(init, repeat, axis=0)
        y = z*scale
        q = bias+y[:, :5]
        v = y[:, 5:10]
        dt = (y[:, 10:11]-3.)/60.
        t = (f[:, 2:3]+dt)*60.
        if output:
            return np.column_stack((q, v, dt*60.))
        a = [0., 0., -9.81]-.13*np.linalg.norm(f[:, 3:], axis=1)[:, None]*f[:, 3:]
        x = np.column_stack((f[:, 0], np.full(len(z), -1.53), f[:, 1]))+dt*(f[:, 3:]+.5*dt*a)
        velocity = f[:, 3:]+a*dt
        p, after = np.split(arm.pose(np.vstack((q, q+.01*v))), 2)
        direction = np.sign(p[:, 4:5])
        normal = direction*p[:, 3:]
        center = p[:, :3]+shift
        gap = x-center
        depth = (gap*normal).sum(1, keepdims=True)
        speed = (after-p)*6000.
        drive = (normal*speed[:, :3]+gap*direction*speed[:, 3:]).sum(1, keepdims=True)
        bounce = .9*velocity+normal*(1.89*drive-1.79*(velocity*normal).sum(1, keepdims=True))
        duration = .69+y[:, 11:12]
        travel = -np.expm1(-.54*duration)/.54
        distance = [0., .72, .78]-x
        distance[:, 2:3] += 9.81*(duration-travel)/.54
        arrival = q-3.*v
        poses = np.column_stack((arrival, q+3.*v))
        excess = poses-np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        deficit = np.maximum(0., abs(arrival-home)-.062*(t-4.5))
        return np.column_stack(((depth-.026)/.003, (gap-depth*normal)/.028,
                                (bounce-distance/travel)/.36, excess/.006, deficit/.044,
                                sink(center, normal)/.002, .30*z, .25*z[:, :5]))

    z, eye = np.zeros((len(keys), 12)), np.eye(12)
    damping = np.full((len(z), 1, 1), 2.)
    for _ in range(25):
        e = residual(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, 12)
        j = (residual(probes).reshape(len(z), 12, -1)-e[:, None])/.0001
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step, -1.3, 1.3)
        better = (residual(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return residual(z, True), (residual(z)**2).sum(1)


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    from .stroke_phase_native import PRACTICE, digest
    assert digest(PLAN) == LOCK and not BANK.exists()
    keys = practice()
    codes, cost = solve(body.Arm(), np.load(SHIFT)['shift'], np.asarray(read(PRACTICE)['limits']), keys)
    print(len(keys), np.percentile(cost, [10, 50, 90, 99]))
    np.savez(BANK, keys=keys, codes=codes, cost=cost)


if __name__ == '__main__':
    run()
