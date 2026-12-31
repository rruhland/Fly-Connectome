"""CL2034 causal adapter on the public stock rejoin stream. No grading dependencies."""
import numpy as np

from . import rival_reversal as arm


class Reversal:
    """Call cue for an eligible withdrawal and add its readout after ordinary control.

    Keep stepping on public readings until the movement ends. A truncated movement
    leaves no update if its six-read observation window has not yet finished.
    """

    def __init__(self, prior, direction, mode="carry"):
        if mode not in arm.ROLES:
            raise ValueError(mode)
        self.mode = mode
        self.prior = arm.Memory(prior)
        self.memory = arm.Memory(prior)
        self.direction = np.array(direction, dtype=float)
        if self.direction.shape != (5,) or not np.isfinite(self.direction).all():
            raise ValueError("Invalid coordinated action")
        self.previous = np.zeros(9)
        self.stop()

    def begin(self):
        if self.mode == "reset":
            self.memory = arm.Memory(self.prior)
        self.stop()

    def stop(self):
        self.f = None
        self.weight = 0.
        self.k = 0
        self.travel = []

    def cue(self, forecast):
        self.stop()
        self.f = np.asarray(forecast).copy()
        self.start = arm.tick(self.f)

    def step(self, packet, q, ref, ordinary):
        if self.f is None:
            return ordinary
        k = self.k
        self.k += 1
        if k == self.start - 2:
            self.old = np.array(q), np.array(ref)
        if k == self.start:
            self.x = arm.inputs(q, ref, *self.old)
            key = self.previous if self.mode == "wrong" else self.x
            self.prediction = self.memory.read(key)
            self.previous = self.x
            gate = arm.demand(self.f, packet, self.x)
            self.weight = gate if self.mode == "constant" else arm.strength(gate, self.prediction)
            if self.mode == "stock":
                self.weight = 0.
        if self.start <= k <= self.start + arm.HORIZON:
            self.travel.append(np.array(q))
            if k == self.start + arm.HORIZON and self.mode not in ("stock", "constant", "frozen"):
                self.memory.write(self.x, arm.excursion(self.travel))
        if not self.weight or k >= 46:
            return ordinary
        change = self.weight * self.direction
        if self.mode == "elbow":
            change[[0, 1, 3, 4]] = 0.
        return arm.command(ordinary, k, self.start, change, np.sign(self.f[0]))
