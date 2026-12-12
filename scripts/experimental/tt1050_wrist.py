"""Recover an unknown rigid wrist lens orientation from two RGB streams.

The old board position, lens intrinsics, left registration and arm link survey
are known. The orientation relative to that board is learned. Only one camera
is stationary. The motor and flight models keep their earlier training.
"""
from collections import deque
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .tt29_fast_camera import native_ball_pixels
from .tt29_vision import Rig
from .tt33_joint import Vision
from .tt37_joint_capture import observed
from .tt37_visual_inertia import LearnedOptics


def center(camera, sight):
    """Remove first-order perspective shift of the area centroid of a sphere."""
    uv = sight.center - camera.center
    slant = np.sqrt(1 + uv @ uv / camera.focal**2)
    return camera.center + uv / (1 + (sight.radius / camera.focal)**2 / slant)


class Registration:
    """Online epipolar fit in the old wrist camera's right/down/forward basis."""

    def __init__(self, checkpoint=None):
        self.rows = deque(maxlen=512)
        self.rotation = np.eye(3)
        self.count = 0
        if checkpoint is not None:
            self.rows.extend(np.array(checkpoint['rows']))
            self.rotation = np.array(checkpoint['rotation'])
            self.count = checkpoint['count']

    def checkpoint(self):
        return dict(rows=np.array(self.rows).tolist(), rotation=self.rotation.tolist(), count=self.count)

    def at(self, camera):
        return replace(camera, rotation=self.rotation.T @ camera.rotation)

    def observe(self, left, nominal, a, b):
        """A left ray and the two optical centers define the ball's plane.

        In the old board frame the rotated wrist ray must lie in that plane.
        Refit three rotation increments against the recent plane normals using
        a robust weighted normal equation. Never need the ball's range.
        """
        if a is None or b is None or a.clipped or b.clipped or min(a.area, b.area) < 4:
            return
        normal = np.cross(left.ray(center(left, a)), nominal.eye - left.eye)
        length = np.linalg.norm(normal)
        if length < .1:
            return
        normal = nominal.rotation @ normal / length
        ray = np.r_[(center(nominal, b) - nominal.center) / nominal.focal, 1.]
        self.rows.append(np.r_[normal, ray / np.linalg.norm(ray)])
        self.count += 1
        if self.count < 12 or self.count % 4:
            return
        data = np.array(self.rows)
        n, d = data[:, :3], data[:, 3:]
        rot = self.rotation
        for _ in range(10):
            u = d @ rot.T
            err = (n * u).sum(axis=1)
            j = np.cross(u, n)
            scale = max(.0012, 2 * np.median(abs(err)))
            weighted = j.T / (1 + (err / scale)**2)
            delta = np.linalg.solve(weighted @ j + .0001*np.eye(3), -weighted @ err)
            rot = Rotation.from_rotvec(delta).as_matrix() @ rot
            if np.linalg.norm(delta) < 1e-7:
                break
        self.rotation = rot


class WristVision:
    """60 Hz control, synchronized left and gripper RGB on even ticks.

    Pass only the two native images and their own encoder timestamp. To run the
    monocular control omit the wrist model and supply just the left image.
    The registration persists, while each point starts a fresh flight track.
    """

    def __init__(self, left, nominal, flight_checkpoint, *, memory=None, learn=True, dt=1/60):
        self.rig = Rig(dict(left=left), None)
        self.nominal = nominal
        self.memory = Registration() if memory is None else memory
        self.learn = learn
        self.vision = Vision(self.rig, dt, raw=True)
        self.vision.eye = LearnedOptics(self.vision.eye, flight_checkpoint)

    def step(self, tick, frames, q):
        if tick % 2:
            if frames is not None:
                raise ValueError('Expected no new RGB on the propagation tick')
            return observed(self.vision, tick, None, q)
        left = frames['left']
        if self.nominal is None:
            # The carried flight readout expects a second array. Supply no
            # second sighting and keep just one camera in the rig.
            images = dict(left=left, right=np.zeros_like(left))
        else:
            wrist = frames['wrist']
            camera = self.nominal.at(q)
            if self.learn:
                self.memory.observe(self.rig.fixed['left'], camera,
                                    native_ball_pixels(left), native_ball_pixels(wrist))
            # TT37 calls its two input slots left and right. The right slot is
            # now a wrist image and receives a new encoder-based pose each time.
            self.rig.fixed['right'] = self.memory.at(camera)
            images = dict(left=left, right=wrist)
        return observed(self.vision, tick, images, q)
