"""CL1724. Passive grip calibration between completed offers. Angles in degrees."""
from statistics import median
from math import isfinite

from .resting_pitch import gravity


class Grip:
    """One instance per setup. Call finish only after the completed record."""

    def __init__(self):
        self.measurements = []

    def before_ready(self, fallback):
        """Return a mount angle for the existing bounded reference function."""
        return median(self.measurements) if self.measurements else fallback

    def finish(self, detections, leveling, settled_pitch):
        """settled_pitch is the three pitch encoder offsets in degrees at Ready."""
        raw = leveling.get('raw')
        residual = gravity(detections)
        if residual is None or raw is None:
            return None
        if len(settled_pitch) != 3:
            raise ValueError("Expected shoulder, elbow and wrist")
        grip = raw['angle'] - (leveling['angle'] + residual) - sum(settled_pitch)
        if not isfinite(grip):
            raise ValueError("Invalid grip observation")
        self.measurements.append(grip)
        return grip
