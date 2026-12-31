"""CL2016. A large correction can itself separate the blade from the nominal arm."""
from pathlib import Path

from . import rival_cushion_live as live


def library(files):
    files.add(Path(__file__))
    return live.library(files)


class Sustained(live.policy.Lift):
    def __init__(self, optical, limits, previous, role="sustain"):
        if role != "sustain":
            raise ValueError(role)
        super().__init__(optical, limits, previous, live.ROLE)

    def issue(self, q, ref, requested):
        if self.value >= .024:
            self.role = "lead"
        return super().issue(q, ref, requested)


class Controller(live.Controller):
    def support(self):
        return Sustained(self.optical, self.limits, self.previous_q)
