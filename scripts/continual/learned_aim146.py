"""A servo on observed early movement, adjusted only between completed attempts.

Only optical marks, an achieved joint displacement and the matching reference
enter the online update. No grade, scene, hidden contact or order index.
"""
from collections import deque
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Flow:
    before: float | None
    after: float
    count: int


def clip(x, size):
    return min(size, max(-size, x))


def reading(marks):
    """Consume (stamp, lateral speed, is_active) from fresh exposures in order."""
    before = deque(maxlen=3)
    after = []
    cue = last = None
    for stamp, speed, active in marks:
        if (not isfinite(stamp) or not isfinite(speed)
                or last is not None and stamp <= last):
            raise ValueError("invalid or unordered optical evidence")
        last = stamp
        v = clip(speed, .5)
        if cue is None:
            if active:
                cue = stamp
            else:
                before.append((stamp, v))
        elif active and stamp - cue <= .135:
            after.append(v)
        else:
            break
    if len(after) < 2:
        return None
    earlier = [v for t, v in before if .0 < cue - t < .15]
    return Flow(sum(earlier)/len(earlier) if earlier else None,
                sum(after)/len(after), len(after))


def triple(x, bound):
    if len(x) != 3 or any(not isfinite(v) or abs(v) > bound or int(v) != v for v in x):
        raise ValueError("expected three bounded pitch counts")
    return tuple(map(int, x))


class Memory:
    """Estimate reached counts needed to achieve the desired early lateral flow."""
    def __init__(self, slope, aim, mode="carry"):
        if not (.001 <= slope <= .05 and abs(aim) <= .22):
            raise ValueError("bad optical response")
        if mode not in ("carry", "first", "reverse", "zero", "requested", "neutral"):
            raise ValueError("unrecognized learning mode")
        self.slope = slope
        self.aim = .0 if mode == "zero" else aim
        self.mode = mode
        self.lessons = deque(maxlen=3)

    def propose(self):
        u = round(clip(sum(self.lessons)/max(1, len(self.lessons)), 16))
        return (u, u, u)

    def receive(self, flow, measured, references):
        requested = triple(references, 16)
        reached = triple(measured, 34)
        if requested != self.propose():
            raise ValueError("required reference not observed")
        if flow is None or self.mode == "neutral" or self.mode == "first" and self.lessons:
            return False
        if not (abs(flow.after) <= .5 and flow.count >= 2):
            raise ValueError("bad optical estimate")
        achieved = sum(reached)/3 if self.mode != "requested" else requested[0]
        desired = achieved + (self.aim - flow.after)/self.slope
        if self.mode == "reverse":
            desired = -desired
        # Attenuate the first estimate. Compensate half the observed shortfall
        # only if asking for more motion on the same side of neutral.
        shortfall = clip(requested[0] - achieved, 5) if desired*requested[0] > 0 else 0.
        self.lessons.append(clip((.8 if not self.lessons else 1.)*desired + .5*shortfall, 24))
        return True
