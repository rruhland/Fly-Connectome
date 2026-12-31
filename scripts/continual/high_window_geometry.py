"""CL1951. Offline fitting of contact pose, drive, time and intended departure."""
from pathlib import Path
import numpy as np

from .high_window_paths import ROOT, SHIFT, TRAJECTORIES, read, save, cpu

OUT = ROOT / 'geometry.json.gz'
SPEED = np.array([.039, .027, .032, .043, .043])


def interpolate(path, t):
    x = 8.*t[:, 0]-480.*path[0, 0]
    k = np.clip(x.astype(int), 0, len(path)-2)
    u = np.clip(x-k, 0., 1.)[:, None]
    return path[k, 1:7]*(1.-u)+path[k+1, 1:7]*u


def solve(arm, shift, path, home, limits, lead):
    lo, hi = limits[1:]
    sign = np.sign(path[len(path)//2, 1])
    # For the two pan directions, vary the nominal impact clock across the flight.
    times = np.tile(np.linspace(path[0, 0]*60., path[-1, 0]*60., 12), 4)
    mode = np.repeat([1., -1., 1., -1.], 12)
    theta = mode * sign
    goals = np.zeros((len(mode), 5))
    goals[:, 0] = theta*1.25
    goals[:, 1] = -.25+.6*mode
    goals[:, 2] = -1.25
    goals[:, 4] = -.72+theta*1.1
    scale = np.r_[np.ones(5), SPEED, 8., .20, .5, .35]

    def residual(z, detail=False):
        repeat = len(z)//len(mode)
        m = np.repeat(mode[:, None], repeat, axis=0)
        initial = np.repeat(goals, repeat, axis=0)
        bias = np.repeat(times[:, None], repeat, axis=0)
        y = z*scale
        q = initial+y[:, :5]
        v = y[:, 5:10]
        t = y[:, 10:11]+bias
        dt = .65+y[:, 11:12]
        land_x, land_y = y[:, 12:13], .77+y[:, 13:14]
        xyz, inbound = np.split(interpolate(path, t), 2, axis=1)
        pose, ahead = np.split(arm.pose(np.vstack((q, q+.01*v))), 2)
        face = np.sign(pose[:, 4:5])
        n = pose[:, 3:]*face
        center = pose[:, :3]+shift
        gap = xyz-center
        depth = np.sum(gap*n, axis=1, keepdims=True)
        tangential = gap-depth*n
        vel = (ahead-pose)*6000.
        drive = np.sum(n*vel[:, :3]+gap*vel[:, 3:]*face, axis=1, keepdims=True)
        out = .9*inbound+n*(1.89*drive-1.79*np.sum(inbound*n, axis=1, keepdims=True))
        travel = -np.expm1(-.54*dt)/.54
        goal = np.column_stack((land_x, land_y, .78+9.81*(dt-travel)/.54))
        target = (goal-xyz)/travel
        poses = np.column_stack((q-4.*v, q+2.*v))
        excess = poses-np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        travel_limit = np.maximum(0., abs(q-3.*v-home)-(t+lead-4.5)*SPEED)
        time_limit = t-np.clip(t, 60*path[0, 0], 60*path[-1, 0])
        wrong = np.maximum(0., -q[:, :1]*m*sign)
        e = np.column_stack(((depth-.026)/.002, tangential/.020, (out-target)/.16, excess/.005,
                             time_limit/.08, wrong/.025, .30*z, travel_limit/.16))
        if detail:
            data = np.column_stack((q, v, t, dt, land_x, land_y, xyz, inbound, center, n,
                                    depth, np.linalg.norm(tangential, axis=1), drive, out, target,
                                    travel_limit, (e**2).sum(axis=1)))
            return data
        return e

    z, eye = np.zeros((len(mode), len(scale))), np.eye(len(scale))
    z[24:, 11:14] = [-.72, -.6*sign, .6]
    damping = np.full((len(z), 1, 1), 2.)
    for _ in range(32):
        e = residual(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, len(scale))
        j = (residual(probes).reshape(len(z), len(scale), -1)-e[:, None])/.0001
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step, -1., 1.)
        better = (residual(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    data = residual(z, True)
    return np.stack([p[np.argmin(p[:, -1])] for p in (data[mode == 1], data[mode == -1])])


def report(m, y):
    print(m['panel'], m['uid'], ' '.join(' '.join([str(round(r[27]*1000)),
          f'{r[15]:.2f}', str(np.round(r[:5], 2)), f'def {max(r[35:40]):.2f}'])
          for r in y), flush=True)


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    z = read(TRAJECTORIES)
    limits = np.asarray(z['limits'])
    arm = body.Arm()
    shift = np.load(SHIFT)['shift']
    rows = []
    for m in z['rows']:
        if m['won']:
            continue
        kwargs = arm, shift, np.asarray(m['tracks'][0]), m['ref'], limits
        options = {}
        for clock, lead in [('free', 120), ('first', m['t']-m['first']),
                            ('wait', m['t']-m['credit']-15)]:
            y = solve(*kwargs, lead)
            if clock == 'wait':
                report(m, y)
            options[clock] = y.tolist()
        rows.append(dict(panel=m['panel'], uid=m['uid'], options=options))
    save(OUT, {Path(__file__), SHIFT, TRAJECTORIES, Path(body.__file__), body.MODEL,
               Path(__file__).with_name('high_window_paths.py')}, rows=rows)
    print(cpu())


if __name__ == '__main__':
    run()
