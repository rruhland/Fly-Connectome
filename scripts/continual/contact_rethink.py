"""CL1811. Offline optical fit of the front rim in the direction of a desired impulse."""
from pathlib import Path

import numpy as np

from . import table_horizon as motion

ROOT = Path("artifacts/cl1811_contact_rethink")
PLAN = ROOT / "PROTOCOL.md"
LOCK = "07186bd0806dbceab2534c1ec3f7a35d8042fa1b37a3e37be3179a8e34071294"
GRID = motion.ROOT / "grid-results.json"
GRID_SHA = "81de5390ccf61fd113452f4d20bf784b4a8808002e44b044aa48c416e4d380fd"
PRIOR_SHA = "f7dd655ffb38445458d3c319423968e89911f30ea0d0ded6cc1efc032b3e69bd"
ROLES = ("early", "sync", "face", "rim")
OUT = ROOT / "trials.json.gz"


def dot(a, b):
    return np.sum(a*b, axis=-1, keepdims=True)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-10)


def support(normal, face):
    """Outermost cylinder point along a given normal, with the face oriented toward it."""
    projection = dot(face, normal)
    radius = unit(normal - projection*face)
    return .076*radius + np.where(projection >= 0., .006, -.006)*face


def impact(kind, pose, ahead, ball, incoming, outgoing):
    """Normal speed at the desired point via the directional derivative of support."""
    center, axis = pose[:, :3], pose[:, 3:]
    rate = 6000.*(ahead-pose)
    gap = ball-center
    if kind == "rim":
        impulse = outgoing-.9*incoming
        normal = unit(impulse)
        point = support(normal, axis)
        desired = point+.020*normal
        # Differentiate the support function .076 sin(a) + .006 abs(cos(a)).
        proj = dot(normal, axis)
        cosine = np.minimum(abs(proj), 1.)
        slope = np.where(proj >= 0., .006, -.006)-.076*proj/np.sqrt(np.maximum(1.-cosine**2, 1.e-8))
        speed = dot(normal, rate[:, :3])+slope*dot(normal, rate[:, 3:])
        distance = (gap-desired)/.004
        extra = np.maximum(cosine-.98, 0.)/.01
    elif kind == "face":
        sign = np.where(axis[:, 1:2] > 0., 1., -1.)
        normal = sign*axis
        depth = dot(gap, normal)
        tangent = gap-depth*normal
        desired = .026*normal+tangent
        speed = dot(normal, rate[:, :3])-sign*dot(gap, rate[:, 3:])
        distance = np.column_stack(((depth-.026)/.003, tangent/.037))
        extra = np.zeros_like(depth)
    else:
        raise ValueError(kind)
    bounce = .9*incoming + normal*(1.89*speed - 1.79*dot(incoming, normal))
    err = np.column_stack((distance, (bounce-outgoing)/.37, extra))
    return err, normal, desired, speed, bounce


def fields(z, clock, cap):
    return (clock + 9.*z[:, 10:11], cap*z[:, :5], cap*z[:, 5:10], np.full_like(z[:, :5], 4.))


def seeds(f, ref, last, cap, prior):
    initial = prior(f, ref, cap)
    n = len(initial)
    rng = np.random.default_rng(1811)
    alt = rng.uniform(-.7, .7, (n, 12))
    alt[:, 10] = np.linspace(.20, .95, n)
    alt[:, 6:8] = np.maximum(0., alt[:, 6:8])
    clock = 60.*f[2]+9.*alt[:, 10:11]
    q = np.tile([0., -1.745, -1.69, .28, -.735], (n, 1))
    q[:, 0] = -np.arcsin(np.clip(f[0]/.44, -.99, .99))
    q[:, 3] += .38*alt[:, 3]
    q[:, 4] += 1.6*alt[:, 4]
    alt[:, :5] = (q-ref-1.5*last-4.*cap*alt[:, 5:10])/(cap*(clock-5.5))
    return np.vstack((initial, alt))


def solve(kind, f, ref, last, ticks, limits, arm, shift, weights, prior, sink):
    """Single best movement from numerical probes of an optical model. No court access."""
    stride, lo, hi = limits[:, :5]
    cap = .8*stride
    clock = 60*f[2]

    def residual(z, report=False):
        t, u, v, mid = fields(z, clock, cap)
        aim = z.copy()
        aim[:, 10] *= 1.5
        ball, incoming, outgoing = motion.flight.target(f, aim)
        target, q, dq = motion.endpoint(ref, last, t, u, v, mid, weights)
        p, ahead = np.split(arm.pose(np.vstack((q, q+.01*dq))), 2)
        p[:, :3] += shift
        ahead[:, :3] += shift
        err, normal, desired, speed, bounce = impact(kind, p, ahead, ball, incoming, outgoing)
        poses = np.hstack((target-mid*v-2.*u, target+v))
        excess = poses-np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        violation = sink(p[:, :3], p[:, 3:])
        value = np.column_stack((err, excess/.004, violation/.002, .23*z,
                                 .42*(v-u)/cap, np.maximum(0., .76-ball[:, 2])/.003,
                                 np.maximum(0., -1.803-ball[:, 1])/.004))
        if not report:
            return value
        loss = (value**2).sum(1)
        i = int(loss.argmin())
        tape = motion.trajectory(ref, last, ticks, t[i], u[i], v[i], mid[i], limits)
        return tape, dict(loss=float(loss[i]), z=z[i].tolist(), q=q[i].tolist(), dq=dq[i].tolist(),
                          pose=p[i].tolist(), speed=float(speed[i, 0]), bounce=bounce[i].tolist(),
                          normal=normal[i].tolist(), desired=desired[i].tolist(),
                          gap=(ball[i]-p[i, :3]).tolist(), ball=ball[i].tolist(), time=float(t[i, 0]),
                          incoming=incoming[i].tolist(), outgoing=outgoing[i].tolist())

    z = seeds(f, ref, last, cap, prior)
    low, high = -np.ones(12), np.ones(12)
    low[10] = max(-1., (12.-clock)/9.)
    high[10] = min(1., (ticks-5.-clock)/9.)
    if low[10] > high[10]:
        raise ValueError("no meeting within horizon")
    z = np.clip(z, low, high)
    damping = np.full((len(z), 1, 1), 2.)
    eye = np.eye(12)
    for _ in range(30):
        e = residual(z)
        probes = (z[:, None] + .0001*eye).reshape(-1, 12)
        j = (residual(probes).reshape(len(z), 12, -1) - e[:, None])/.0001
        step = np.linalg.solve(j @ j.transpose(0, 2, 1) + damping*eye, j @ e[:, :, None])
        trial = np.clip(z - step[:, :, 0], low, high)
        better = (residual(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return residual(z, True)
