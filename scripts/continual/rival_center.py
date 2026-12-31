"""CL2004. A measured late reach for a high arrival near the center."""
import numpy as np

from . import rally_extension as brake, rally_rebuild as rear


def enabled(f, branch):
    """Public ordinary cue and the current movement of the earlier controller."""
    return (branch in ("wait", "rejoin") and f is not None and
            abs(f[0]) < .20 and f[1] > 1.16 and 0. < f[2] < .55)


def linear(z, ref, n):
    # Continue with the target velocity through the last three reads to impact.
    k = np.arange(n+1)
    d = max(1., z[10]-3.)
    v = (z[:5]-ref-3.*z[5:10])/d
    return ref+np.minimum(d, k)[:, None]*v+np.clip(k-d, 0., 6.)[:, None]*z[5:10]


class Drive:
    """Consume a single causal optical history and current joint readings."""
    def __init__(self, bank, limits, f, previous, mode, revise):
        self.bank = bank
        self.limits = np.asarray(limits)[:, :5]
        self.f = np.asarray(f)
        self.previous = np.asarray(previous[:5])
        self.mode, self.revise = mode, revise
        self.history = []
        self.revision = None

    def plan(self, k, f, q, ref):
        z = rear.code(self.bank, f)
        z[10] -= k
        step, lo, hi = self.limits
        n = 46-k
        if self.mode == "rear":
            return np.asarray(rear.steer(z, ref, self.limits, n, (q-self.previous)/step))
        if self.mode == "brake":
            path = brake.curve(z, q, q-self.previous, n)
        elif self.mode == "linear":
            path = linear(z, ref, n)
        else:
            raise ValueError(self.mode)
        # Track each absolute waypoint using only feasible reference increments.
        tape = []
        for goal in path[1:]:
            u = np.clip((np.clip(goal, lo, hi)-ref)/step, -.8, .8)
            tape.append(u)
            ref = ref+u*step
        return np.asarray(tape)

    def issue(self, k, q, ref, packet):
        if k >= 46:
            return np.zeros(5)
        if len(self.history) != k:
            raise ValueError("Out of order joint sample")
        q, ref = np.asarray(q)[:5], np.asarray(ref)[:5]
        if not k:
            self.tape = self.plan(0, self.f, q, ref)
        self.history.append(packet)
        if self.revise and self.revision is None:
            pair = rear.renewed(self.history)
            if pair is not None:
                tick, fresh = pair
                assert tick == k
                if 60.*fresh[2]-k >= 8. and fresh[1] >= 1.12 and fresh[0]*self.f[0] > 0.:
                    self.tape[k:] = self.plan(k, fresh, q, ref)
                    self.revision = k
        self.previous = q.copy()
        return self.tape[k]
