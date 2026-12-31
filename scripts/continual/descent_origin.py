"""CL1943. Estimate time to the first encounter from delivered images only."""
from dataclasses import dataclass
from math import isfinite, sqrt

from .release_identity import Locks
from .wrist_descent import Pair

RADIUS = .020
AGE = .040
ROLES = ("base", "both", "side", "wrist", "fixed", "reverse")


@dataclass(frozen=True)
class Origin:
    side: float | None
    wrist: float | None
    duration: float | None
    side_n: int
    wrist_n: int


def _origin(marks, radius, y, gravity):
    """A small displacement has a large timing uncertainty. Ignore reused stamps."""
    weights = total = 0.
    n = 0
    for stamp, mark in marks.items():
        if mark is None:
            continue
        distance = (mark[1]-y)/radius
        if distance >= .14:
            total += distance * (stamp - AGE - sqrt(2*RADIUS*distance/gravity))
            weights += distance
            n += 1
    return (total/weights if n else None), n


def observe(frames: list[Pair], now, gravity, *, drop_side=False):
    """Times are seconds in the same host coordinate. Earlier than now is required."""
    if not all(map(isfinite, (now, gravity))) or gravity <= 0:
        raise ValueError("Need a finite clock and positive gravity")
    locks = Locks()
    read = side_at = wrist_at = -float("inf")
    ref = None
    side, wrist = {}, {}
    for f in frames:
        if not (read <= f.read <= now and side_at < f.side_at <= f.read):
            raise ValueError("Unavailable or unordered side observation")
        read, side_at = f.read, f.side_at
        hand = None
        if f.wrist_at is not None:
            if not wrist_at <= f.wrist_at <= read:
                raise ValueError("Unavailable or unordered wrist observation")
            wrist_at = f.wrist_at
            hand = dict(stamp=wrist_at, ball=f.wrist)
        lock = locks.observe(read, side_at, f.side, f.face, hand)
        if lock is not None:
            ref = lock, f.face[1], f.wrist[2], wrist_at
            side.clear()
            wrist.clear()
        elif ref:
            side[side_at] = f.side
            if hand and wrist_at > ref[3]:
                wrist[wrist_at] = f.wrist
    if ref is None:
        return Origin(None, None, None, 0, 0)
    (_, sy, sr, wy), face, wr, _ = ref
    gap = (face-sy)/sr - 1.
    if gap <= 0:
        return Origin(None, None, None, 0, 0)
    if drop_side:
        last = next((t for t in reversed(side) if side[t] is not None), None)
        side.pop(last, None)
    st, ns = _origin(side, sr, sy, gravity)
    wt, nw = _origin(wrist, wr, wy, gravity)
    return Origin(st, wt, sqrt(2*RADIUS*gap/gravity), ns, nw)


def arrival(clock: Origin, now, original, wrist_bias=0.):
    if not all(map(isfinite, (now, original, wrist_bias))):
        raise ValueError("Nonfinite decision time")
    side = None if clock.side is None else clock.side+clock.duration
    wrist = None if clock.wrist is None else clock.wrist+wrist_bias+clock.duration
    present = [t for t in (side, wrist) if t is not None]
    both = sum(present)/len(present) if present else original
    return dict(base=original, both=both, side=original if side is None else side,
                wrist=original if wrist is None else wrist, fixed=now+.050, reverse=2*original-both)


def phases(horizon, predictions):
    """Bounded retiming of a previously learned joint-rate field, in 30 Hz reads."""
    return {k: horizon+max(-.5, min(.5, 30*(predictions[k]-predictions["base"]))) for k in ROLES}
