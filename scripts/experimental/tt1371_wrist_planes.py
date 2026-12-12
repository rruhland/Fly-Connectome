"""Causal wide-angle wrist flight from ray planes and a bounce-time search."""
from collections import deque
from functools import lru_cache

import numpy as np

from . import tt1121_wrist_rebound as prior


@lru_cache
def velocity_bank():
    with np.load(prior.course.OPTIC) as data:
        approach = data['rebound_states']
        incoming = approach[(approach[:, 1] < -1.) & (approach[:, 2] < -.9)]
    return np.median(incoming, axis=0), np.std(incoming, axis=0)


def planes(camera, sight):
    """Two ray planes and one apparent-area equation, each in pixel units."""
    offset = prior.center(camera, sight) - camera.center
    f = camera.focal
    slant = np.sqrt(1 + offset @ offset / f**2)
    # The major radius of a projected sphere grows by the slant factor.
    # Its geometric mean radius gives axial depth, not Euclidean range.
    axial = prior.BALL_RADIUS * f * np.sqrt(slant) / sight.radius
    matrix = np.array([[f, 0., -offset[0]], [0., f, -offset[1]],
                       [0., 0., sight.radius]]) @ camera.rotation / axial
    target = matrix @ camera.eye
    target[2] += sight.radius
    sigma = np.array([.16, .16, .10]) * max(1., 1.5/sight.radius)
    return matrix / sigma[:, None], target / sigma


def fit(rays, times, weights=None):
    """Linear least squares per candidate bounce time. No descent seed required."""
    rebound = prior.practice()
    mean, spread = velocity_bank()
    stamp, matrix, target = map(np.asarray, zip(*rays, strict=True))
    dt = stamp[None, :] - times[:, None]
    before = dt <= 0.
    drag = np.where(before, prior.damp(mean), prior.damp(mean * rebound.ratio))
    travel = -np.expm1(-drag * dt) / drag
    fall = (dt - travel) / drag
    pre = np.where(before, travel, 0.)[:, :, None, None]
    post = np.where(before, 0., travel)[:, :, None, None]
    # Unknowns are the common impact position and two 3D velocities.
    h = np.concatenate([np.broadcast_to(matrix, pre.shape[:2] + (3, 3)),
                        pre * matrix, post * matrix], axis=-1)
    y = target - fall[:, :, None] * (matrix @ prior.VERTICAL)
    regularizer = np.zeros((7, 9))
    regularizer[0, 2] = 1/.003
    regularizer[1:4, 3:6] = np.diag(1/spread)
    regularizer[4:, 3:6] = np.diag(-rebound.ratio/rebound.uncertainty)
    regularizer[4:, 6:] = np.diag(1/rebound.uncertainty)
    baseline = np.r_[rebound.height/.003, mean/spread, np.zeros(3)]
    a = h.reshape(len(times), -1, 9)
    b = y.reshape(len(times), -1, 1)
    left = a.swapaxes(1, 2)
    if weights is not None:
        left = left * np.repeat(weights, 3)
    rhs = left @ b + (regularizer.T @ baseline)[:, None]
    x = np.linalg.solve(left @ a + regularizer.T @ regularizer, rhs)[:, :, 0]
    residual = (a @ x[:, :, None] - b).reshape(len(times), -1, 3)
    errors = np.sum(residual**2, axis=-1)
    loss = np.sum((x @ regularizer.T - baseline)**2, axis=1) + np.sum(
        errors if weights is None else weights * errors, axis=1)
    idx = np.argmin(loss)
    return times[idx], x[idx], errors[idx], loss[idx]


def estimate(rays):
    now = rays[-1][0]
    when, _, errors, _ = fit(rays, now + np.arange(-.24, .171, .005))
    weights = np.minimum(1., 9./np.maximum(errors, .01))
    when, x, errors, loss = fit(rays, when + np.arange(-.01, .0101, .0005), weights)
    if loss > 8 * len(rays) or abs(x[0]) > .84 or not -1.42 < x[1] < -.03:
        return None
    if not -7.5 < x[4] < -1.5 or x[5] >= -.9:
        return None
    return when, x


class Readout:
    def __init__(self):
        self.rays = deque(maxlen=11)
        self.turn = None

    def step(self, tick, camera, sight, stock):
        now = tick/60
        if sight is not None and sight.area >= 2:
            if self.rays and now-self.rays[-1][0] > .12:
                self.rays.clear()
            self.rays.append((now, *planes(camera, sight)))
            if len(self.rays) >= 4 and sight.area >= 5:
                result = estimate(self.rays)
                if result is not None:
                    self.turn = (*result, now)
        if self.turn is not None:
            when, x, seen = self.turn
            age = now - when
            if now-seen <= .145 and -.16 <= age <= .24:
                v = x[3:6] if age < 0. else x[6:9]
                optical = prior.advance(x[:3], v, age)
                if -1.58 < optical[1] < -.20 and (stock is None or stock[4] < 0.):
                    return optical
        return stock


class WristPlanes(prior.WristOnly):
    def __init__(self, nominal, memory):
        super().__init__(nominal, memory)
        self.readout = Readout()

    def step(self, tick, image, q):
        stock = super().step(tick, image, q)
        camera, sight = (None, None) if image is None else (self.at(q), prior.native_ball_pixels(image))
        return self.readout.step(tick, camera, sight, stock)
