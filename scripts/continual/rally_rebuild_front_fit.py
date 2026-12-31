"""CL1964. Fit an early crossing with the front reach and opposite face."""
from pathlib import Path
import numpy as np

from .rally_rebuild_teacher import read, pins, SHIFT, cpu
from .high_window_geometry import interpolate, TRAJECTORIES

ROOT = Path('artifacts/cl1964_rally_rebuild_front')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '1b315f703ab3abb1b35beade286881f4747c8feb28640c8d193edac32ccf4439'
CAP = np.array([.042, .027, .032, .043, .043])


def fit(arm, shift, home, limits, keys, sight, receipt, path=None, *, steps=34):
    """Practice only. Fit arrivals and correct velocity at the rigid patch."""
    side = np.sign(keys[:, :1])
    zero = np.zeros_like(side)
    initial = np.hstack([1.38*side, .10+zero, -1.19+zero, .03+zero, -.74-1.37*side])
    bias = np.hstack([-.036*side, .021+zero, .013+zero, .013+zero, zero])
    scale = np.array([.57, .59, .6, .7, .54, .057, .042, .043, .056, .042, 8., .17, .36, .36])
    lo, hi = limits[1:]
    start = np.asarray(home)
    leads = np.column_stack([sight, receipt, sight, sight, sight])

    def loss(z, detail=False):
        repeat = len(z)//len(keys)
        def copies(data):
            return np.repeat(data, repeat, axis=0)
        f, sign = copies(keys), copies(side)
        dx = z*scale
        q = copies(initial)+dx[:, :5]
        v = copies(bias)+dx[:, 5:10]
        dt = (dx[:, 10:11]-5.8)/60.
        t = (f[:, 2:3]+dt)*60.
        if path is None:
            x0 = np.column_stack((f[:, 0], np.full(len(f), -1.53), f[:, 1]))
            inbound = f[:, 3:]
            a = [0., 0., -9.81]-.13*np.linalg.norm(inbound, axis=1, keepdims=True)*inbound
            x = x0+dt*(inbound+.5*dt*a)
            velocity = inbound+a*dt
        else:
            x, velocity = np.split(interpolate(path, t), 2, axis=1)
        p, next_p = np.split(arm.pose(np.vstack((q, q+.01*v))), 2)
        speed = (next_p-p)*6000.
        center = p[:, :3]+shift
        normal = -p[:, 3:]
        gap = x-center
        depth = np.sum(gap*normal, axis=1, keepdims=True)
        tangent = gap-depth*normal
        drive = np.sum(normal*speed[:, :3]+gap*speed[:, 3:], axis=1, keepdims=True)
        departure = .90*velocity+normal*(1.84*drive-1.77*np.sum(velocity*normal, axis=1, keepdims=True))
        duration = .505+dx[:, 11:12]
        travel = -np.expm1(-.54*duration)/.54
        destination = np.hstack([-.34*sign+dx[:, 12:13], .70+dx[:, 13:14], .78+9.81*(duration-travel)/.54])
        goal = (destination-x)/travel
        prep = q-4.*v
        horizon = (t+copies(leads)-6.)
        speed_limit = np.maximum(0., abs(v)-CAP)
        debt = np.maximum(0., abs(prep-start)-CAP*horizon)
        poses = np.hstack([prep, q+2.*v])
        excess = poses-np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        radius = np.linalg.norm(tangent, axis=1, keepdims=True)
        net_travel = np.clip(-x[:, 1:2]/np.maximum(departure[:, 1:2], .2), .05, .8)
        net_time = -np.log1p(-.54*net_travel)/.54
        net_height = x[:, 2:3]+departure[:, 2:3]*net_travel-9.81*(net_time-net_travel)/.54
        error = np.hstack([(depth-.026)/.0017, tangent/.023, (departure-goal)/.16,
                           np.maximum(0., radius-.051)/.008, excess/.005, debt/.047,
                           speed_limit/.0012, np.minimum(0., normal[:, 1:2]-.75)/.02,
                           (net_height-np.maximum(net_height, 1.03))/.044, (x[:, 1:2]+1.275)/.081, speed[:, 3:]/4., .68*z])
        if detail:
            return np.hstack([q, v, 60.*dt, radius, x, center, normal, drive, departure, goal,
                              debt, duration, np.sum(error**2, axis=1)[:, None]])
        return error

    z, eye = np.zeros((len(keys), len(scale))), np.eye(len(scale))
    damping = np.full((len(z), 1, 1), 2.)
    for _ in range(steps):
        e = loss(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, len(scale))
        j = (loss(probes).reshape(len(z), len(eye), -1)-e[:, None])/.0001
        change = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-change, -1., 1.)
        better = (loss(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return loss(z, True)


def solve(arm, shift, limits, m):
    k = np.array(m['f'])[None, :]
    path = np.array(m['tracks'][0])
    z = fit(arm, shift, m['ref'], limits, k, [m['t']-m['first']], [m['t']-m['credit']], path)[0]
    z[10] += k[0, 2]*60.
    return z


if __name__ == '__main__':
    from scripts.experimental import tt1065_rotary_transfer as body
    data = read(TRAJECTORIES)
    for m in data['rows']:
        if m['won'] or m['panel'] != 909:
            continue
        z = solve(body.Arm(), np.load(SHIFT)['shift'], np.asarray(data['limits']), m)
        print(m['i'], z.round(3))
