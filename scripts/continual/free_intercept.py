"""CL907. Offline practice generator with freely chosen interception time."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl907_free_intercept')
PRACTICE = Path('artifacts/cl488_fresh_revision/online/live-0.json.gz')


def speeds(games):
    rates = []
    for game in games:
        q = np.stack([o[2][:5] for p in game['points'] for o in p['obs']])
        for r in game['requests']:
            a = r['tick']
            x = q[a:a+round(r['clock'])]
            rates.extend(abs(x[5:] - x[:-5])/5.)
    return np.quantile(rates, .95, axis=0)


def endpoints(z, initial, cap, clock):
    t = clock + 6.*z[:, 10:11]
    u, v = z[:, :5]*cap, z[:, 5:10]*cap
    q = initial + (t-4.5)*u + 4.*v
    return t, q, u, v


def ramp(t, duration):
    # Integral of a linear speed change from zero to one.
    a = np.clip(t, 0., duration)
    return .5*a*a/duration + np.maximum(0., t-duration)


def rates(z, initial, cap, clock, limits):
    t, _, u, v = endpoints(z, initial, cap, clock)
    step, lo, hi = limits[:, :5]
    k = np.arange(47)[None, :]
    start = ramp(k, 1.)
    switch = ramp(k-t+6., 4.)
    release = ramp(k-t-1., 4.)
    path = initial + (start-switch)[:, :, None]*u[:, None] + (switch-release)[:, :, None]*v[:, None]
    return np.diff(np.clip(path, lo, hi), axis=1)/step


def target(f, z):
    # Approximate inbound drag over a short interval around the cue plane.
    dt = .1*z[:, 10:11]
    vel = f[3:]
    a = np.array([0., 0., -9.81]) - .13*np.linalg.norm(vel)*vel
    x = np.array([f[0], -1.53, f[1]]) + dt*(vel+.5*dt*a)
    inbound = vel + dt*a
    duration = .69 + .19*z[:, 11:12]
    travel = -np.expm1(-.54*duration)/.54
    destination = np.array([0., .72, .78]) - x
    destination[:, 2:3] += 9.81*(duration-travel)/.54
    return x, inbound, destination/travel


def residual(z, arm, shift, initial, cap, f, limits):
    x, incoming, outgoing = target(f, z)
    t, q, u, v = endpoints(z, initial, cap, f[2]*60.)
    pose, ahead = np.split(arm.pose(np.vstack([q, q+.01*v])), 2)
    speed = (ahead-pose)*6000.
    gap = x - pose[:, :3] - shift
    n = -pose[:, 3:]
    depth = (gap*n).sum(1, keepdims=True)
    tangential = gap-depth*n
    # Velocity at the surface point, including paddle rotation.
    drive = (n*speed[:, :3]+gap*speed[:, 3:]).sum(1, keepdims=True)
    bounce = .9*incoming + n*(1.89*drive-1.79*(incoming*n).sum(1, keepdims=True))
    lo, hi = limits[1:, :5]
    start = initial + (t-6.5)*u
    poses = np.column_stack([start, q+v])
    violation = poses - np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
    return np.column_stack([(depth-.026)/.003, tangential/.037, (bounce-outgoing)/.37,
                            violation/.006, .23*z, .42*(v-u)/cap])


def solve(arm, shift, initial, cap, f, limits):
    def errors(z):
        return residual(z, arm, shift, initial, cap, f, limits)
    # Same starts and budgets for both fits. Numerical probes of the body
    # model only. No outcomes, derivatives through physics or native search.
    rng = np.random.default_rng(907)
    z = rng.uniform(-.65, .65, (12, 12))
    z[:, 0] = np.clip(-3*f[0]+.35*z[:, 0], -.98, .98)
    z[:, 1:3] = np.clip(2.1*(f[1]-.90)+.45*z[:, 1:3], .001, .96)
    z[:, 3] = -.56+.55*z[:, 3]
    z[:, 4] = np.clip(2.2*f[0]+.35*z[:, 4], -.97, .97)
    z[0, 5:] = 0.
    damping = np.full((len(z), 1, 1), 2.)
    eye = np.eye(z.shape[1])
    for _ in range(22):
        e = errors(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, z.shape[1])
        j = (errors(probes).reshape(len(z), len(eye), -1)-e[:, None])/.0001
        rhs = j @ e[:, :, None]
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, rhs)[:, :, 0]
        trial = np.clip(z-step, -1., 1.)
        better = (errors(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping *= np.where(better, .45, 5.)[:, None, None]
        damping = np.clip(damping, .001, 1.e7)
    cost = (errors(z)**2).sum(1)
    i = int(cost.argmin())
    return z[i], float(cost[i])
