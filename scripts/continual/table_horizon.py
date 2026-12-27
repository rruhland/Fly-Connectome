"""CL1802. Learn the response to joint increments. Offline intercept teacher only."""
from pathlib import Path

import numpy as np

from . import free_intercept as flight

ROOT = Path("artifacts/cl1802_table_horizon")
PLAN = ROOT / "PROTOCOL.md"
LOCK = "3557612baa0a481b9b0b1e5f1969996d5af9830621aba20f77f31703e1a585d2"
TRANSIT = ROOT.parent / "cl1791_transit/trials.json.gz"
TRANSIT_HASH = "4877ac35166802aa41e49942453aa63a0d33f3b80ed5751fc47157712a17b6d2"
ROLES = ("update", "frozen", "sync", "ideal")
TAPS = 8
HORIZON = 72


class Tracking:
    """Ridge model of measured minus commanded angle, independently on each joint."""

    def __init__(self):
        self.gram = np.tile(.002 * np.eye(TAPS), (5, 1, 1))
        self.cross = np.zeros((5, TAPS))
        self.n = 0

    def observe(self, position, reference):
        if position.shape != reference.shape or position.ndim != 2 or position.shape[1] != 5:
            raise ValueError("expected matching streams with five columns")
        if len(reference) <= TAPS:
            return
        x = windows(reference).transpose(1, 0, 2)
        y = (position[TAPS:] - reference[TAPS:]).T
        self.gram += x.transpose(0, 2, 1) @ x
        self.cross += np.einsum("jki,jk->ji", x, y)
        self.n += len(y[0])

    def weights(self):
        return np.linalg.solve(self.gram, self.cross[..., None])[..., 0]


def windows(reference):
    return np.lib.stride_tricks.sliding_window_view(
        np.diff(reference, axis=0), TAPS, axis=0
    )[..., ::-1]


def practice(games):
    model = Tracking()
    for game in games:
        point, = game["points"]
        obs = point["obs"]
        for stroke in game["requests"]:
            start = stroke["tick"]
            end = start + round(60 * stroke["choice"]["f"][2])
            rows = obs[start:min(stroke.get("recovery", end), end) + 1]
            model.observe(*(np.array([r[j][:5] for r in rows]) for j in (2, 3)))
    return model


def references(origin, commands, limits):
    stride, low, high = limits[:, :5]
    path = np.empty((len(commands) + 1, 5))
    path[0] = origin
    for i, u in enumerate(commands):
        path[i + 1] = np.clip(path[i] + stride*u, low, high)
    return path


def prediction(ref, weights):
    if len(ref) <= TAPS:
        return ref.copy()
    measured = ref.copy()
    measured[TAPS:] += np.einsum("ijk,jk->ij", windows(ref), weights)
    return measured


def interpolate(path, tick):
    k = int(tick)
    if k < TAPS or k + 1 >= len(path):
        return None
    velocity = path[k+1] - path[k]
    return path[k] + (tick - k)*velocity, velocity


def substitute(radius, proposal):
    return (radius > .076 and proposal["radius"] <= .055
            and proposal["exit"] <= .60 and proposal["depth"] <= .002)


def fields(z, clock, budget):
    # CL925's wide window. Parameter 10 moves the meeting from -12 to +6 ticks.
    t = clock - 3. + 9.*z[:, 10:11]
    u, v = budget*z[:, :5], budget*z[:, 5:10]
    mid = 4. + 1.75*z[:, 12:17]
    return t, u, v, mid


def endpoint(ref, last, t, u, v, mid, weights):
    """Evaluate the filter at contact, extending each transition continuously.

    At t >= 11 the eight-step history begins after the three-tick initial
    blend. Only the terminal transition contributes a change of velocity.
    """
    target = ref + 1.5*last + (t - 1.5 - mid)*u + mid*v
    phase = mid[..., None] + 2. - np.arange(TAPS + 1)
    displacement = flight.ramp(phase, 4.)
    velocity = np.clip(phase*.25, 0., 1.)
    d = np.einsum("ijk,jk->ij", -np.diff(displacement, axis=2), weights)
    a = np.einsum("ijk,jk->ij", -np.diff(velocity, axis=2), weights)
    reached = target + u*weights.sum(1) + (v - u)*d
    return target, reached, v + (v - u)*a


def trajectory(ref, last, ticks, t, u, v, mid, limits):
    stride, low, high = limits[:, :5]
    k = np.arange(ticks + 1)[:, None]
    entry = flight.ramp(k, 3.)
    change = flight.ramp(k - t + mid + 2., 4.)
    release = flight.ramp(k - t - 1., 4.)
    path = ref + (k - entry)*last + (entry - change)*u + (change - release)*v
    tape = np.diff(np.clip(path, low, high), axis=0) / stride
    if np.max(abs(tape)) > .8 + 1.e-10:
        raise ValueError("command bound exceeded")
    return np.clip(tape, -.8, .8)


def solve(f, ref, last, budget, limits, arm, shift, seeds, sink, weights, sync, ticks):
    """Numerically probe an optical model, without rollout or gradients through physics."""
    clock = 60*f[2]
    lo, hi = limits[1:, :5]

    def error(z, report=False):
        t, u, v, mid = fields(z, clock, budget)
        aim = z.copy()
        aim[:, 10] = 1.5*z[:, 10] - .5
        ball, incoming, outgoing = flight.target(f, aim)
        target, q, dq = endpoint(ref, last, t, u, v, mid, weights)
        p, next_p = np.split(arm.pose(np.vstack((q, q + .01*dq))), 2)
        rate = 6000.*(next_p - p)
        sign = np.where(p[:, 4:5] > 0., 1., -1.)
        n = sign*p[:, 3:]
        gap = ball - p[:, :3] - shift
        depth = (n*gap).sum(1, keepdims=True)
        tangent = gap - depth*n
        speed = (n*rate[:, :3] - gap*sign*rate[:, 3:]).sum(1, keepdims=True)
        bounce = .9*incoming + n*(1.89*speed - 1.79*(n*incoming).sum(1, keepdims=True))
        overlap = sink(p[:, :3] + shift, p[:, 3:])
        # Both reference poses bracket the entire striking transition.
        poses = np.hstack((target - mid*v - 2.*u, target + v))
        excess = poses - np.clip(poses, np.tile(lo, 2), np.tile(hi, 2))
        errors = np.column_stack((
            (depth - .026)/.003, tangent/.037, (bounce - outgoing)/.37, excess/.006,
            .23*aim[:, :12], .42*(v - u)/budget, .15*z[:, 12:17], overlap/.002,
            np.maximum(0., .78 - ball[:, 2])/.003,
        ))
        if not report:
            return errors
        cost = (errors**2).sum(1)
        i = int(cost.argmin())
        tape = trajectory(ref, last, ticks, t[i], u[i], v[i], mid[i], limits)
        return tape, dict(
            code=z[i].tolist(), target=target[i].tolist(), speed=v[i].tolist(),
            predicted=q[i].tolist(), velocity=dq[i].tolist(), mid=mid[i].tolist(),
            clock=float(t[i, 0]), cost=float(cost[i]), depth=float(overlap[i]),
            radius=float(np.linalg.norm(tangent[i])), exit=float(np.linalg.norm(bounce[i] - outgoing[i])),
        )

    z = np.pad(seeds(f, ref, budget), ((0, 0), (0, 5)))
    lower = -np.ones(17)
    upper = np.ones(17)
    lower[10] = max(-1., (14. - clock)/9.)
    upper[10] = min(1., (ticks - 5. - clock + 3.)/9.)
    if lower[10] > upper[10]:
        raise ValueError("meeting outside horizon")
    if sync:
        lower[12:] = upper[12:] = 0.
    z = np.clip(z, lower, upper)
    damping = np.full((len(z), 1, 1), 2.)
    eye = np.eye(17)
    for _ in range(24):
        e = error(z)
        probes = (z[:, None] + .0001*eye).reshape(-1, 17)
        j = (error(probes).reshape(len(z), 17, -1) - e[:, None])/.0001
        if sync:
            j[:, 12:] = 0.
        step = np.linalg.solve(j @ j.transpose(0, 2, 1) + damping*eye, j @ e[:, :, None])
        trial = np.clip(z - step[:, :, 0], lower, upper)
        better = (error(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    return error(z, True)
