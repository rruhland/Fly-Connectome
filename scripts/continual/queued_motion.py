"""CL1475. Landing-time feedback for five direct joint references at 60 Hz.

All arguments come from a proposed public motion, encoders or write receipts.
The caller owns delivery. A pending row is a rate that has not landed yet.
"""
import numpy as np


class Response:
    """One independent three-term ridge regression per axis, in stride units."""

    def __init__(self):
        self.gram = np.tile(.25*np.eye(3), (5, 1, 1))
        self.rhs = np.tile([.5, .2, .25], (5, 1))*.25
        self.n = 0

    def fit(self, q, ref, scale):
        """Add one complete public point. Do not difference across point boundaries."""
        q, ref = np.asarray(q)/scale, np.asarray(ref)/scale
        v = np.diff(q, axis=0)
        x = np.stack((ref[1:-1]-q[1:-1], v[:-1], np.diff(ref, axis=0)[1:]), axis=2)
        self.gram += np.einsum('taj,tak->ajk', x, x)
        self.rhs += np.einsum('taj,ta->aj', x, v[1:])
        self.n += len(x)

    def update(self, gap, velocity, applied, measured):
        x = np.stack((gap, velocity, applied), axis=1)
        self.gram += x[:, :, None]*x[:, None, :]
        self.rhs += x*measured[:, None]
        self.n += 1

    def weights(self):
        return np.linalg.solve(self.gram, self.rhs[..., None])[..., 0].T

    def prior(self, roll=0, mass=100):
        """Retain the mean and give the data the weight of mass observations."""
        result = Response()
        if self.n:
            for b, a in ((result.gram, self.gram), (result.rhs, self.rhs)):
                b += (np.roll(a, roll, axis=0)-b)*mass/self.n
        return result


def advance(weights, q, v, ref, target):
    """The following error uses the last applied reference before this change."""
    a, b, c = weights
    delta = a*(ref-q) + b*v + c*(target-ref)
    return q+delta, delta


def landing(weights, q, velocity, ref, queued):
    """Predict only movement already committed, in order of actual receipt."""
    for target in queued:
        q, velocity = advance(weights, q, velocity, ref, target)
        ref = target
    return q


def target_rate(target, reference, stride):
    """Remove reference debt at the earliest legal write, respecting the rate limit."""
    return np.clip((target-reference)/stride, -.8, .8)


def references(initial, rates, limits):
    stride, lo, hi = limits[:, :5]
    targets = [initial.copy()]
    for u in rates:
        targets.append(np.clip(targets[-1]+stride*u, lo, hi))
    return np.array(targets)


class Feedback:
    """Retain response statistics across cues, reset transient motion per cue."""

    def __init__(self, response, limits, clock, update=True, use_queue=True):
        self.response = response
        self.stride = limits[0, :5].copy()
        self.clock = clock
        self.update = update
        self.use_queue = use_queue
        self.last = None
        self.shadow_tick = 0

    def issue(self, tick, q, ref, queued, desired):
        """Return a rate and a pre-write encoder forecast. References are absolute.

        desired[0] is the reference at the cue. desired[k] comes from the
        current motor proposal for k ticks after the cue, never a future read.
        queued contains absolute targets after clipping at the known stops.
        """
        end = tick + len(queued)
        if end+1 >= len(desired) or tick != self.shadow_tick:
            raise ValueError('Expected consecutive updates and a full proposed reference')
        if self.last is None:
            v = np.zeros(5)
            self.shadow = (q.copy(), v)
        else:
            prev, previous_v, before = self.last
            v = q-prev
            if self.update:
                s = self.stride
                self.response.update((before-prev)/s, previous_v/s, (ref-before)/s, v/s)
        self.last = (q.copy(), v, ref.copy())
        weights = self.response.weights()
        future = landing(weights, q, v, ref, queued) if self.use_queue else q
        # Keep the on-time comparison causal even if the motor revises its
        # proposal at the next exchange. Commit just the present interval.
        position, velocity = self.shadow
        self.shadow = advance(weights, position, velocity, desired[tick], desired[tick+1])
        self.shadow_tick += 1
        target = landing(weights, position, velocity, desired[tick], desired[tick+1:end+1])
        fade = np.clip((self.clock-end-2)/4, 0., 1.)
        trim = np.clip(.5*(target-future)/self.stride, -.12, .12)*fade
        last = queued[-1] if len(queued) else ref
        return target_rate(desired[end+1]+self.stride*trim, last, self.stride), future
