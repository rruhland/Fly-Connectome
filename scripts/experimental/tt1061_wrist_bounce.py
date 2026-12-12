"""Observe TT1060 from the stock wrist PCB, alone or with the left camera."""
import numpy as np

from .tt4_arena import BALL_RADIUS
from .tt19_so101 import WRIST_CAMERA
from .tt29_fast_camera import StereoRenderer, native_ball_pixels
from .tt29_vision import Rig
from .tt1050_wrist import center
from .tt1060_bounce_world import BounceWorld

WIDTH, HEIGHT = 384, 288


def _sight(frame):
    sight = native_ball_pixels(frame)
    return None if sight is None or sight.area < 12 or sight.clipped else sight


def monocular(camera, sight):
    """Recover range from the angular size of a known 40 mm ball.

    For a sphere at optical depth z the silhouette's minor radius squared
    is f² r² / (z² - r²). Its major/minor ratio is sqrt(1 + rho²/(z²-r²))
    for lateral displacement rho. Invert area and centroid together to
    correct oblique silhouettes without querying a simulator or depth map.
    """
    if sight is None:
        return None
    uv = (sight.center - camera.center) / camera.focal
    area = (sight.radius / camera.focal)**2
    beta = area
    for _ in range(3):
        beta = area / np.sqrt(1. + uv @ uv / (1. + beta))
    depth = BALL_RADIUS * np.sqrt(1. + 1. / beta)
    offset = np.r_[uv / (1. + beta), 1.] * depth
    return camera.eye + offset @ camera.rotation


def hybrid(left, wrist, a, b):
    """Intersect rays from two RGB silhouettes. Return None for missing pairs."""
    if a is None or b is None:
        return None
    va = left.ray(center(left, a))
    vb = wrist.ray(center(wrist, b))
    rays = np.stack((va, -vb), axis=1)
    ab = np.linalg.lstsq(rays, wrist.eye - left.eye, rcond=None)[0]
    p, q = left.eye + ab[0] * va, wrist.eye + ab[1] * vb
    if min(ab) <= 0 or np.linalg.norm(p - q) > .008:
        return None
    return (p + q) / 2


class WristWorld(BounceWorld):
    """Same physical court and public 60 Hz observations, two sensor choices."""

    def __init__(self, *, view='hybrid', physics=None):
        if view not in ('hybrid', 'wrist'):
            raise ValueError('Expected hybrid or wrist')
        self.view = view
        super().__init__(physics=physics)
        self.arena.width, self.arena.height = WIDTH, HEIGHT
        rig = Rig.from_arena(self.arena)
        self._wrist = rig.wrist
        self._lenses = {'left': rig.fixed['left']} if view == 'hybrid' else {}

    def rgb(self):
        if self.view == 'wrist':
            return {'wrist': self.arena.render_wrist()}
        if self._renderer is None:
            self._renderer = StereoRenderer(self.arena)
            self._renderer.cameras[1].fixedcamid = self.arena.model.camera(WRIST_CAMERA).id
        frames = self._renderer.capture()
        return {'left': frames['left'], 'wrist': frames['right']}

    def _position(self, frames, q):
        wrist = self._wrist.at(q)
        b = _sight(frames['wrist'])
        if self.view == 'wrist':
            return monocular(wrist, b)
        return hybrid(self._lenses['left'], wrist, _sight(frames['left']), b)

    def record(self):
        return dict(super().record(), view=self.view)

    def reissue(self, tape, *, verify_rgb=True):
        if tape['view'] != self.view:
            raise ValueError('Different camera configuration')
        return super().reissue(tape, verify_rgb=verify_rgb)
