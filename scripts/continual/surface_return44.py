"""CL2044. A contact-specific memory with its own rate of adaptation."""
from dataclasses import replace
import numpy as np
from . import speed_curve_memory as old, surface_memory40 as prior

MODES = ("ordinary", "recall", "forget", "fast", "frozen")


class Player(old.Memory):
    def __init__(self, donor, view):
        if view not in MODES:
            raise ValueError(view)
        super().__init__(donor.prior, donor.gains, donor.kind, "carry")
        self.view = view
        self.context = prior.Recall(.024, .070, view=="recall", .18)
        self.level = 0.
        self.updated = 0

    def update(self, record):
        if self.view == "frozen" or record is None:
            return
        super().update(record)
        approach, relative, precision = record.arcs[0][:3]
        if precision <= 0.:
            return
        # Common CL1981 correction for the first turn, estimated near 1.9 m/s.
        # First turns on CL2039 cluster there. Keep the old low-speed slope.
        e = float(np.clip(relative - old.BASE + .003, -.29, .29))
        if self.view in ("recall", "forget"):
            self.context.observe(e)
            self.level = self.context.read()
        elif self.view == "fast":
            self.level += .5*(e-self.level)
        self.updated += 1

    def estimate(self):
        reading = super().estimate()
        if self.view in ("frozen", "ordinary") or self.updated == 0:
            return reading
        return replace(reading, level=old.BASE+float(np.clip(self.level, -.23, .23)))

    def observe(self, record):
        self.update(None if record is None else old.observation.Reading(**record))

    def summary(self):
        return dict(state=self.estimate().values().tolist(), seen=self.updated, count=self.count)
