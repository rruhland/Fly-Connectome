"""CL1802 follow-up. Keep an active joint bound in the same optical tangent."""
import numpy as np

from . import moving_pairs as legacy
from . import table_horizon as model

PLAN = model.ROOT / "DIRECT.md"
LOCK = "1bfde5eb0f1f4be0b5578d0b4a976af2409f9c06a8da7426e12674316793551d"
ROLES = ("carry", "clip", "freeze", "reset", "blind", "legacy")


def readout(z, slope, residual, lower, upper, redistribute):
    """Fix the most excessive coefficient, then allocate only remaining freedom.

    One tangent throughout. A fixed coordinate never reenters. This gives a
    bounded approximation, without claiming the exact constrained optimum.
    """
    active = np.zeros(len(z), dtype=bool)
    gram = slope @ slope.T + 2.*np.eye(len(z))
    rhs = -slope @ residual
    step = np.zeros_like(z)
    while not active.all():
        free = ~active
        step[free] = np.linalg.solve(gram[np.ix_(free, free)], (rhs - gram[:, active] @ step[active])[free])
        raw = z + step
        limited = np.clip(raw, lower, upper)
        if not redistribute:
            return limited, int(np.count_nonzero(limited != raw))
        excess = np.where(free, abs(raw - limited), 0.)
        j = int(excess.argmax())
        if not excess[j]:
            return limited, int(active.sum())
        active[j] = True
        step[j] = limited[j] - z[j]
    return np.clip(z + step, lower, upper), int(active.sum())


def correct(f, ref, last, old, code, budget, limits, arm, shift, coef, ticks, redistribute):
    """Single local relation from the practiced stroke to the required correction."""
    low, high = limits[1:, :5]
    clock = 60.*f[2]
    minimum, maximum = np.full(12, -1.), np.full(12, 1.)
    minimum[10] = max(-1., (14. - clock)/9.)
    maximum[10] = min(1., (ticks - 5. - clock + 3.)/9.)
    if minimum[10] > maximum[10]:
        raise ValueError("outside duration bounds")
    t0 = np.clip(clock + code[10], 11., ticks - 5.)
    v0 = np.clip(code[5:10], -budget, budget)
    u0 = (old + code[:5] - ref - 1.5*last - 4.*v0) / (t0 - 5.5)
    z = np.clip(np.r_[u0/budget, v0/budget, (t0 - clock + 3.)/9., 0.], minimum, maximum)

    def residual(x):
        t, u, v, mid = model.fields(np.pad(x, ((0, 0), (0, 5))), clock, budget)
        target, q, _ = model.endpoint(ref, last, t, u, v, mid, coef)
        aim = x.copy()
        aim[:, 10] = 1.5*x[:, 10] - .5
        ball, incoming, outgoing = model.flight.target(f, aim)
        p, next_p = np.split(arm.pose(np.vstack((q, q + .01*v))), 2)
        rate = 6000.*(next_p - p)
        n = -p[:, 3:]
        gap = ball - p[:, :3] - shift
        depth = (n*gap).sum(1, keepdims=True)
        tangent = gap - depth*n
        speed = (n*rate[:, :3] + gap*rate[:, 3:]).sum(1, keepdims=True)
        bounce = .9*incoming + n*(1.89*speed - 1.79*(n*incoming).sum(1, keepdims=True))
        poses = np.hstack((target - mid*v - 2.*u, target + v))
        excess = poses - np.clip(poses, np.tile(low, 2), np.tile(high, 2))
        return np.column_stack((
            (depth - .026)/.003, tangent/.037, (bounce - outgoing)/.37,
            excess/.006, .23*aim, .42*(v - u)/budget,
        ))

    values = residual(np.vstack((z, z + .0001*np.eye(12))))
    jacobian = (values[1:] - values[0]) / .0001
    choice, bound = readout(z, jacobian, values[0], minimum, maximum, redistribute)
    t, u, v, mid = model.fields(np.pad(choice[None], ((0, 0), (0, 5))), clock, budget)
    tape = model.trajectory(ref, last, ticks, t[0], u[0], v[0], mid[0], limits)
    predicted = values[0] + (choice - z) @ jacobian
    return tape, dict(bound=bound, chord=float(np.linalg.norm(predicted)), code=choice.tolist())


def decision(role, bank, pace, f, old, ref, last, ticks, limits, arm, shift, budget, coef):
    info = pace.target.inputs(bank, arm, shift, f, old, limits)
    if np.linalg.norm(info[-1][0]) <= .055:
        return None
    if role == "legacy":
        tail, r = legacy.correct(f, ref, last, old, info[0], budget, limits, arm, shift)
        return tail[:ticks], dict(radius=r)
    if role not in ROLES:
        raise ValueError(role)
    return correct(f, ref, last, old, info[0], budget, limits, arm, shift,
                   np.zeros_like(coef) if role == "blind" else coef, ticks, role != "clip")
