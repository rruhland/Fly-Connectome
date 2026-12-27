"""CL1866. Passive wrist center estimates from public, already delivered views."""
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np

from .release_identity import Locks

GRAVITY = 9.81/.020
RADIUS = .5
Mark = tuple[float, float, float]


@dataclass(frozen=True)
class Pair:
    read: float
    side_at: float
    side: Mark | None
    face: Mark | None
    wrist_at: float | None
    wrist: Mark | None


@dataclass(frozen=True)
class Context:
    """No field for the target wrist center, detector verdict or any later read."""
    side_at: float
    wrist_at: float
    side_rest: Mark
    wrist_rest: Mark
    side: Mark
    prior: tuple[tuple[float, Mark], ...]


def mark(values):
    if values is None:
        return None
    x, y, r = values
    if not all(map(isfinite, (x, y, r))) or r <= 0:
        raise ValueError("Invalid center or scale")
    return x, y, r


def available(frame):
    w = frame.get("wrist")
    g = frame["gate"]
    return Pair(g["read"], g["stamp"], mark(frame["ball"]), mark(frame["face"]),
                w["stamp"] if w else None, mark(w["ball"]) if w else None)


def prepare(previous: list[Pair], read, stamp, ball, wrist_at):
    """The final position is neither used nor available here."""
    last_read = side_at = wrist_time = -float("inf")
    lock = None
    prior = []
    locks = Locks()
    for p in previous:
        if p.read < last_read or not side_at < p.side_at <= p.read:
            raise ValueError("Out-of-order or unavailable side mark")
        side_at, last_read = p.side_at, p.read
        hand = None
        if p.wrist_at is not None:
            if not wrist_time <= p.wrist_at <= p.read:
                raise ValueError("Out-of-order or unavailable wrist mark")
            wrist_time = p.wrist_at
            hand = dict(stamp=wrist_time, ball=p.wrist)
        current = locks.observe(p.read, p.side_at, p.side, p.face, hand)
        if current is not None:
            lock = (tuple(current[:3]), p.wrist)
            prior = []
            at = wrist_time
        if lock and p.wrist and p.wrist_at is not None and p.wrist_at > at:
            prior.append((wrist_time, p.wrist))
            at = wrist_time
    if read < last_read or not side_at < stamp <= read:
        raise ValueError("Out-of-order or unavailable terminal side mark")
    if wrist_at is not None and not wrist_time <= wrist_at <= read:
        raise ValueError("Out-of-order or unavailable terminal wrist mark")
    if not lock:
        return None, "no_lock"
    if not ball or wrist_at is None:
        return None, "missing"
    if wrist_at == wrist_time:
        return None, "repeat"
    if abs(wrist_at-stamp) > .052 or read-wrist_at > .068 or read-stamp > .085:
        return None, "stale"
    side_rest, wrist_rest = lock
    if ball[1] <= side_rest[1]:
        return None, "no_fall"
    return Context(stamp, wrist_at, side_rest, wrist_rest, mark(ball), tuple(prior)), "ready"


def relative(position, reference):
    return (np.array(position[:2])-reference[:2])/reference[2]


def project(distance, delta):
    """Vertical distance in held radii from an apparent stationary release."""
    if distance < 0:
        raise ValueError("Downward displacement required")
    return .5*GRAVITY*max(0., sqrt(2*distance/GRAVITY)+delta)**2


def inputs(ctx: Context, clock_error=0.):
    """Regress the correction to the local ray, in units of projected distance."""
    d = float(relative(ctx.side, ctx.side_rest)[1])
    dt = ctx.wrist_at-ctx.side_at+clock_error
    distance = project(d, dt)
    xx = residual = 0.
    denom = .5**2
    for t, p in ctx.prior:
        dx, dy = relative(p, ctx.wrist_rest)
        if dy >= .14:
            xx += dx*dy
            denom += dy*dy
        residual = float(np.clip(dy-project(d, t-ctx.side_at+clock_error), -1., 1.))
    slope = xx/denom
    u, v, r = ctx.wrist_rest
    feature = np.array([1., (u-320)/80, (v-240)/80, (r-20)/4, (ctx.side_rest[2]-20)/4,
                        slope/.25, residual/.5, dt/.032])
    return distance*np.array([slope, 1.]), distance*feature


def fit(examples, scramble=False):
    base, design = zip(*(inputs(c) for c, _ in examples), strict=True)
    x = np.array(design)
    y = np.array([relative(p, c.wrist_rest) for c, p in examples])-base
    if scramble:
        y = np.roll(y, 1, axis=0)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]), x.T@y)


def predict(ctx: Context, weights=None, clock_error=0.):
    base, features = inputs(ctx, clock_error)
    if weights is None:
        return base
    return base+features@weights


def mismatch(predicted, observed):
    if observed is None:
        return None
    return float(np.linalg.norm(predicted-observed))
