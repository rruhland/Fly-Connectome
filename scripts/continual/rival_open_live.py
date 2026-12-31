"""CL2024. Early opening extension for a CL1980 family public player."""
from pathlib import Path
import json

import numpy as np

from . import rival_open as motor, rival_lattice as lattice

WEIGHTS = Path("artifacts/cl2024_rival_open/movement.json")


def load(files):
    files.update([WEIGHTS, Path(__file__), *(Path(m.__file__) for m in
                  (motor, lattice, motor.arrival_clock, motor.intercept_memory, motor.posture_reserve))])
    direction = np.asarray(json.loads(WEIGHTS.read_bytes())["direction"], dtype=float)
    if direction.shape != (11,) or not np.isfinite(direction).all():
        raise ValueError("opening motor")
    return direction


def rear(bank, home, f, ref, limits, direction=None, lag=1.5):
    z = motor.code(None, bank, home, f, ref, "rear")
    if direction is not None:
        z = lattice.transform(f, z, direction)
    return motor.posture_reserve.approach(z, ref, limits, lag=lag)


class Opening:
    """Caller supplies the ordinary cue on its first actual request and stops on recovery."""
    def __init__(self, bank, direction, limits):
        self.bank = bank
        self.direction = direction
        self.limits = limits
        self.track = motor.Onset()
        self.home = self.onset = self.cue = self.tape = None
        self.t = 0
        self.finished = False

    def issue(self, packet, ref, forecast=None, recovering=False):
        if self.finished:
            return None
        ref = np.asarray(ref)[:5]
        if self.home is None:
            self.home = ref.copy()
        t = self.t
        self.t += 1
        if recovering or (forecast is not None and self.onset is None):
            self.finished = True
            return None
        if self.onset is None:
            first = self.track.update(packet)
            if first is None:
                return None
            self.onset = t
            self.tape = rear(self.bank, self.home, first, ref, self.limits)
        if forecast is not None:
            self.cue = t
            self.tape = rear(self.bank, self.home, forecast, ref, self.limits, self.direction)
        k = t - (self.cue if self.cue is not None else self.onset)
        return self.tape[k] if k < len(self.tape) else np.zeros(5)


def extend(base):
    """Keep the inherited follow-up player, optical learning and recovery unchanged."""
    class Controller(base):
        def __init__(self, ordinary, *args, opening, **kwargs):
            super().__init__(ordinary, *args, **kwargs)
            self.opening = opening

        def point(self):
            super().point()
            self.first_offer = Opening(self.ordinary.player.acquired, self.opening, self.limits)

        def step(self, receipt, x, q, ref, view):
            n = len(self.ordinary.requests)
            u = super().step(receipt, x, q, ref, view)
            f = self.ordinary.player.f if n < len(self.ordinary.requests) else None
            active = self.first_offer.issue(x, ref, f, self.ordinary.recovering)
            if active is None:
                return u
            self.previous = active.copy()
            return active
    return Controller
