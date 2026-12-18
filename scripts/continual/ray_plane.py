"""Compare prior predictions using consistency of the two public bearings."""
from collections import deque
import numpy as np
from . import wrist_drift as drift


class Selector:
    def __init__(self, plane=True):
        self.model = drift.Drift()
        self.errors = deque(maxlen=5)
        self.plane = plane

    def start(self):
        self.model.start()

    def prefer(self):
        if not self.errors:
            return False
        fixed, corrected = np.median(self.errors, axis=0)
        return bool(corrected < fixed)

    def observe(self, time, outer, single, t, eye, rotation, local):
        current = drift.packet(t, eye, rotation, local)
        bracket = drift.probe.interpolate(self.model.previous, current, time)
        self.model.previous = current
        if single is None or bracket is None:
            return single, False, False
        raw = bracket[1]
        adjusted = bracket[4:].reshape(3, 9) @ drift.turn(self.model.estimate()).ravel()
        direction = adjusted if self.prefer() else raw
        point = None
        if np.linalg.norm(np.cross(outer[1], direction)) > .03:
            point = drift.probe.vision.intersect(outer, np.stack([bracket[0], direction]))
        normal = np.cross(outer[1], bracket[0]-outer[0]) if self.plane else single-bracket[0]
        distance = np.linalg.norm(normal)
        if distance > 1.e-6:
            normal /= distance
            def error(v):
                unit = v / np.linalg.norm(v)
                return abs(normal @ unit) if self.plane else np.linalg.norm(normal-unit)
            self.errors.append((error(raw), error(adjusted)))
        update = drift.residual(bracket, single)
        if update is not None:
            self.model.history.append(update)
        return (single if point is None else point), True, point is not None
