"""CL2082. Offline practice with measured poses, including those on failed drives."""
import numpy as np

from .rally_shift82 import CAP, SPEED, PLANE, K


def dot(a, b):
    return (a*b).sum(1, keepdims=True)


def pool(histories, arm, shift):
    """Turn every prior approach into candidate incoming positions and velocities.

    Solve an approximate linear collision law backwards for a centered return.
    The incoming key describes which ball could have used the motion. It need
    not be the one that was presented.
    """
    q, v = [], []
    for values in histories:
        if len(values) < 8:
            continue
        q.extend(values[5:-1])
        v.extend((values[6:]-values[4:-2])*.5)
    q, v = np.asarray(q), np.asarray(v)
    back, p, ahead = np.split(arm.pose(np.vstack((q-v, q, q+v))), 3)
    n = p[:, 3:]*np.sign(p[:, 4:5])
    x = p[:, :3]+shift+.023*n
    push = dot(n, (ahead[:, :3]-back[:, :3])*30.)
    duration = .66
    distance = -np.expm1(-.54*duration)/.54
    out = ([0., .71, .78+9.81*(duration-distance)/.54]-x)/distance
    vn = (1.84*push-dot(out, n))/.87
    vel = (out-n*dot(out, n))/.90+n*vn
    d = np.clip((PLANE-x[:, 1:2])/np.minimum(-1., vel[:, 1:2]), -.18, .18)
    acc = [0., 0., -9.81]-.13*np.linalg.norm(vel, axis=1, keepdims=True)*vel
    key = np.hstack(((x+d*(vel+.5*d*acc))[:, [0, 2]], d, vel+d*acc))
    ok = ((n[:, 1] > .64) & (abs(x[:, 0]) < .53) & (x[:, 2] > .77) &
          (vel[:, 1] < -1.) & (vel[:, 1] > -7.) & (abs(vel[:, 0]) < 3.5))
    return key[ok], q[ok], v[ok]


def seeds(data, f, initial, count):
    """Retrieve distinct full arm configurations without conditioning on route."""
    key, q, v = data
    selected = []
    for g, r in zip(f, initial, strict=True):
        delta = (key-g)/[.115, .091, 1., 1.01, 1.31, 1.24]
        delta[:, 2] = key[:, 2]/.13
        need = abs(q-r)-CAP*(g[2]*60.-K-2.-key[:, 2:3]*60.)
        cost = (delta**2).sum(1)+np.sum(np.maximum(need, 0.)**2, axis=1)/.16**2
        choices = []
        for _ in range(count):
            i = cost.argmin()
            choices.append(np.r_[q[i], np.clip(v[i], -SPEED, SPEED), -key[i, 2]*60.])
            cost += 9.*np.exp(-np.sum((q-q[i])**2, axis=1)/.39)
        selected.extend(choices)
    return np.asarray(selected)


def solve(arm, shift, limits, f, initial, seed, *, steps=24):
    """Offline finite probes of an optical surrogate. No native derivatives."""
    lo, hi = limits[1:]
    scales = np.r_[np.full(5, .64), SPEED, 7., .17, .42, .35]
    bias = np.column_stack((seed, np.tile([.64, .0, .71], (len(seed), 1))))
    vin = f[:, 3:]
    a = [0., 0., -9.81]-.13*np.linalg.norm(vin, axis=1, keepdims=True)*vin
    origin = np.column_stack((f[:, 0], np.full(len(f), PLANE), f[:, 1]))

    def loss(z, details=False):
        replicas = len(z)//len(seed)
        def extend(x):
            return x if replicas == 1 else np.repeat(x, replicas, axis=0)
        code = extend(bias)+scales*z
        q, v, dt = code[:, :5], code[:, 5:10], code[:, 10:11]/60.
        clock = (extend(f[:, 2:3])+dt)*60.-K
        vel = extend(vin)+dt*extend(a)
        x = extend(origin)+dt*(extend(vin)+.5*dt*extend(a))
        pos, ahead = np.split(arm.pose(np.vstack((q, q+.01*v))), 2)
        n = pos[:, 3:]*np.sign(pos[:, 4:5])
        delta = x-pos[:, :3]-shift
        depth = dot(delta, n)
        tangent = delta-n*depth
        rate = (ahead-pos)*6000.
        drive = dot(n, rate[:, :3])-dot(delta, rate[:, 3:])*np.sign(pos[:, 4:5])
        launch = .90*vel+n*(1.84*drive-1.77*dot(vel, n))
        duration = code[:, 11:12]
        travel = -np.expm1(-.54*duration)/.54
        aim = np.hstack((code[:, 12:], .78+9.81*(duration-travel)/.54))
        err = launch-(aim-x)/travel
        early = q-4.*v
        pre = early-extend(initial)
        debt = np.maximum(0., abs(pre)-CAP*np.maximum(1., clock-4.5))
        both = np.column_stack((q+1.5*v, early))
        limits_error = both-np.clip(both, np.tile(lo+.01, 2), np.tile(hi-.01, 2))
        t_cross = np.clip(-x[:, 1:2]/np.maximum(.5, launch[:, 1:2]), 0., .95)
        time = -np.log1p(-.54*t_cross)/.54
        net = x[:, 2:3]+launch[:, 2:3]*t_cross-9.81*(time-t_cross)/.54
        residual = np.column_stack((
            (depth-.022)/.0022, tangent/.022, err/.15, .59*z,
            limits_error/.009, debt/.038, np.maximum(abs(v)-SPEED, 0.)/.002,
            np.minimum(0., n[:, 1:2]-.68)/.017, rate[:, 3:]/3.7,
            np.minimum(net-1.08, 0.)/.042, np.minimum(x[:, 2:3]-.835, 0.)/.018,
            np.minimum(clock-8., 0.)/.18, np.maximum(clock-39., 0.)/.40))
        if details:
            return code[:, :11], np.sum(residual**2, axis=1)
        return residual

    z = np.zeros((len(seed), len(scales)))
    eye = np.eye(len(scales))
    damping = np.full((len(seed), 1, 1), 3.)
    for _ in range(steps):
        e = loss(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, len(eye))
        j = (loss(probes).reshape(len(z), len(eye), -1)-e[:, None])/.0001
        change = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-change, -1., 1.)
        better = (loss(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .43, 4.)[:, None, None], .001, 1.e7)
    return loss(z, True)


def train(arm, shift, limits, data, f, ref, count):
    keys, starts = np.repeat(f, count, axis=0), np.repeat(ref, count, axis=0)
    seed = seeds(data, f, ref, count)
    blocks = np.array_split(np.arange(len(keys)), (len(keys)+127)//128)
    codes, costs = zip(*(solve(arm, shift, limits, keys[i], starts[i], seed[i]) for i in blocks), strict=True)
    return np.vstack(codes).reshape(len(f), count, 11), np.hstack(costs).reshape(len(f), count)
