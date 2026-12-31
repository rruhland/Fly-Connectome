"""CL2015. Public movement rule. No game identities, simulator or grade inputs."""
from dataclasses import dataclass

import numpy as np

from . import rival_window as actor, rival_pressure_live as pressure

ROLES = ("frozen", "reset", "carry")


def active(f):
    return bool(abs(f[0])<.18)


@dataclass(frozen=True)
class Strike:
    speed: np.ndarray
    offset: np.ndarray

    def issue(self, tape, code, f, ref, limits, amount):
        if not active(f):
            return tape
        motion = pressure.model.motor
        if f[2]<.40:
            code = motion.transform(f, code, self.offset)
            tape = motion.motion.approach(code, ref, limits, lag=1.5)
        if not 9.<code[10]<41.:
            raise ValueError("outside demonstrated timing range")
        return actor.command(tape, code, limits[0], self.speed, amount, np.sign(f[0]), brief=True)


class Controller(pressure.Controller):
    """Keep the pressure player's ordinary memory, adding a fixed acquired stroke."""
    def __init__(self, ordinary, models):
        base, self.strike = models
        super().__init__(ordinary, base)
        self.amount = actor.Memory().weight

    def cue(self, t, ref, f):
        super().cue(t, ref, f)
        a = self.move
        if not pressure.candidate(self.branch, a.trigger) or not active(f):
            return
        z = pressure.origin(self.models.wide, f, a.ref, self.models.normal, a.original, a.bridge)
        w = self.practice.weight(f) if self.mode=="learned" else 0.
        if self.mode not in ("learned", "stock"):
            raise ValueError("unexpected pressure policy")
        code = pressure.model.motor.transform(f, z, self.practice.direction*w)
        a.drive = self.strike.issue(a.drive, code, f, a.ref, self.limits, self.amount(f))
        self.current["medial"] = "offset" if f[2]<.40 else "brief"
