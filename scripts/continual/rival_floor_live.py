"""CL2010. Apply the frozen lift after the pressure player issues its direct request."""
from pathlib import Path

import numpy as np

from . import rival_pressure_live as pressure, rival_floor_hold as hold

SHIFT = Path("artifacts/cl159_signed_gap/observations.npz")


def library(files):
    """Load only the earlier optical arm and signed correction."""
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update({Path(__file__), body.MODEL, SHIFT, *[Path(m.__file__) for m in
                  (body, pressure, pressure.base, hold, hold.first)]})
    with np.load(SHIFT) as data:
        return body.Arm(), data["shift"]


class Controller(pressure.Controller):
    def __init__(self, ordinary, models, optical=None):
        super().__init__(ordinary, models)
        self.optical = library(set()) if optical is None else optical
        self.floor = None

    def point(self):
        super().point()
        self.floor = None

    def support(self):
        return hold.controller(self.optical, self.limits, self.previous_q, "rim")

    def cue(self, t, ref, f):
        super().cue(t, ref, f)
        self.floor = self.support() if self.branch in ("low", "wide") else None

    def command(self, t, u):
        # The inherited step leaves the drive on the live recovery read.
        # Pressure, revisions and bypasses are all resolved by the base arm.
        requested = super().command(t, u)
        if self.floor is None or t-self.finish >= 46:
            return requested
        return self.floor.issue(self.q, self.ref, requested)
