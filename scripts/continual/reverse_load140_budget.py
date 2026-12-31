"""A trailing positive travel budget for public pitch references. No device I/O."""
from collections import deque
from dataclasses import replace
from math import isfinite, tau

TICK = tau / 4096


class Budget:
    """Track previously issued references, in counts relative to the first one."""

    def __init__(self, bounds, step):
        if (len(bounds) != 3 or any(not 1 <= x <= 68 or x != int(x) for x in bounds)
                or step not in (4, 6, 8)):
            raise ValueError("invalid simulated projection")
        self.bounds = tuple(bounds)
        self.step = step
        self.held = (0, 0, 0)
        self.history = deque()

    def record(self, when, counts):
        if not (isfinite(when) and len(counts) == 3 and
                all(abs(x) <= 34 and int(x) == x for x in counts) and
                (not self.history or self.history[-1][0] < when)):
            raise ValueError("invalid acknowledged reference")
        # The previous target was held until this acknowledgment.
        self.history.append((when, self.held))
        self.held = tuple(counts)

    def project(self, now, command):
        if not (isfinite(now) and len(command) == 3 and
                all(abs(x) <= 2*self.step and int(x) == x for x in command) and
                (not self.history or self.history[-1][0] <= now)):
            raise ValueError("bad command or receipt order")
        while self.history and self.history[0][0] < now-.101-1.e-12:
            self.history.popleft()
        out = []
        for i, (u, b, q) in enumerate(zip(command, self.bounds, self.held, strict=True)):
            lowest = min([q] + [v[i] for _, v in self.history])
            remaining = b + lowest - q
            if remaining < 0:
                raise ValueError("reference outside recovery budget")
            # At most two increments are needed to stop from the simulated
            # rate limit, which is twice the allowed change in rate.
            out.append(min(u, remaining, (remaining+self.step)//2))
        return tuple(out)


def constrain(actor, bounds, step):
    """Attach only to an offline actor supporting a public proposal and receipt."""
    budget = Budget(bounds, step)
    predict, accept = actor.predict, actor.accept
    home = None

    def propose(obs, **kwargs):
        nonlocal home
        raw = predict(obs, **kwargs)
        if home is None:
            home = obs.ref[1:4]
        if not raw.enabled:
            return raw
        u = tuple(round(x / TICK) for x in raw.change[1:4])
        v = budget.project(obs.time, u)
        return replace(raw, change=(0., *(x*TICK for x in v), 0.))

    def commit(receipt):
        accept(receipt)
        if receipt.valid and not receipt.hold and not receipt.resumed:
            actual = [round((x-y)/TICK) for x, y in zip(receipt.issued[1:4], home, strict=True)]
            budget.record(receipt.ack, actual)

    actor.predict, actor.accept = propose, commit
    return actor
