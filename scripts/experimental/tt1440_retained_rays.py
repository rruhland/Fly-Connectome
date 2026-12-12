"""Retain the long optical history but let stale fits expire for motor control."""
from . import tt1416_occluded_arc as arc

OUTPUT_LIMIT = .145


class Readout(arc.Readout):
    """Preserve TT1416 internal state. Restore TT1371's public prediction horizon."""

    def step(self, tick, camera, sight, stock):
        estimate = super().step(tick, camera, sight, stock)
        if self.turn is not None and tick/60 - self.turn[2] > OUTPUT_LIMIT:
            return stock
        return estimate


class RetainedRays(arc.planes.WristPlanes):
    def __init__(self, nominal, memory):
        super().__init__(nominal, memory)
        self.readout = Readout()
