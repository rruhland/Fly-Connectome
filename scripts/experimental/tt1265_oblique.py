"""Recover elongated wrist sightings and bridge brief occlusions in table play."""
from dataclasses import replace

import numpy as np

from . import so101_shared_camera as shared, tt1050_wrist as eye
from .tt37_rebound import ReboundReadout, accel
from .tt1061_wrist_bounce import hybrid


def silhouette(camera, sight):
    """Check a sphere's expected extent, allowing oblique full ellipses.

    TT29 flags a low compactness component as clipped even inside the frame.
    For a sphere, projected area is pi times minor radius squared times
    slant. The major axis points away from the principal point.
    """
    if sight is None or (sight.clipped and sight.area < 4):
        return None
    uv = (sight.center - camera.center) / camera.focal
    slant = np.sqrt(1 + uv @ uv)
    half_extent = sight.radius * np.sqrt((1 + uv**2) / slant)
    room = np.minimum(sight.center, [camera.width - 1, camera.height - 1] - sight.center)
    if np.any(room <= half_extent):
        return None
    return sight


def bridge(left, sight, turn, now):
    """Project the short TT37 rebound forecast onto the current left ray."""
    if sight is None or turn is None:
        return None
    when, center, post, pre = turn
    age = now - when
    if not -.04 <= age < .155:
        return None
    velocity = pre if age < 0 else post
    predicted = center + age * velocity + .5 * age**2 * accel(velocity)
    ray = left.ray(eye.center(left, sight))
    depth = (predicted - left.eye) @ ray / (ray @ ray)
    point = left.eye + depth * ray
    if depth <= 0 or np.linalg.norm(predicted - point) > .025:
        return None
    return point


class ObliqueReadout(ReboundReadout):
    """Keep the learned impulse and table-height bank, change its point input."""

    def __init__(self, checkpoint, *, fallback=True):
        super().__init__(checkpoint)
        self.fallback = fallback

    def flight(self, now, frames, flight, rig):
        left, wrist = (rig.fixed[k] for k in ('left', 'right'))
        a = eye.native_ball_pixels(frames['left'])
        if a is not None and a.clipped:
            a = None
        b = silhouette(wrist, eye.native_ball_pixels(frames['right']))
        point = hybrid(left, wrist, a, b)
        if self.fallback and point is None:
            point = bridge(left, a, self.turn, now)
        state = (None if flight is None or now - flight.time > .07
                 else np.r_[*flight.advance(now)])
        updated = self.update(now, point, state)
        if updated is None or point is None:
            return flight
        return replace(flight, position=updated[:3], velocity=updated[3:], time=now)


class ObliqueVision(eye.WristVision):
    def __init__(self, left, nominal, flight_checkpoint, *, fallback=True, **kwargs):
        super().__init__(left, nominal, flight_checkpoint, **kwargs)
        if nominal is not None:
            self.vision.eye.filter = ObliqueReadout(flight_checkpoint, fallback=fallback)


class CameraPlayer(shared.CameraPlayer):
    """Drop-in shared player. Only change the two-camera table readout."""

    def begin(self, mode):
        super().begin(mode)
        if mode == 'table' and self.left is not None:
            self.tracker.vision.eye.filter = ObliqueReadout(shared.observations.course.OPTIC)
