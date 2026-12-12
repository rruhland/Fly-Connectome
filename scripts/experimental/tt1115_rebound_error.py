"""Learn the discrepancy between requested and observed rebound from two arcs."""
import numpy as np

from . import tt1094_sparse_controls as S

T = S.M.T


def intersection(incoming, outgoing, gravity):
    """Time and velocities at the optical intersection, in ticks and m/s.

    Ballistic fits share gravity, so their height difference is linear in
    time. Discard near-tangent intersections and inconsistent time order.
    The tick on a delayed packet is the original capture time.
    """
    p, v = T.ballistic(incoming, gravity)
    q, w = T.ballistic(outgoing, gravity)
    left = incoming[-1][0]
    right = outgoing[0][0]
    age = (outgoing[-1][0] - left) / 60
    dq = q[2] - w[2] * age - gravity * age**2 / 2 - p[2]
    w[2] += gravity * age
    jump = w[2] - v[2]
    if jump <= .8:
        return
    dt = -dq / jump
    tick = left + dt * 60
    # Allow a contact-straddling sample or a small depth residual.
    if not left - 1 <= tick <= right + 1:
        return
    v[2] -= gravity * dt
    w[2] -= gravity * dt
    if v[2] < -.4 and w[2] > .4:
        return tick, v, w


class Rebound(S.Synced):
    """Keep TT1094's actions and learn the response to the *requested* shot.

    An effective face tilt and rebound coefficient absorb arm tracking
    errors. They need not describe the material properties of the paddle.
    The controller sees only timestamped optics, encoders and references.
    """
    def reset(self):
        super().reset()
        self.approach = None

    def update(self, x):
        if x is None:
            return
        old = self.h
        request = self.last
        super().update(x)
        if old is not self.h:
            self.approach = (old[-6:], request)

    def adapt(self):
        incoming, request = self.approach
        self.before = self.approach = None
        fit = intersection(incoming, self.h, self.g)
        if fit is None or request is None:
            return
        tick, v, w = fit
        _, _, tilt, speed, aim = request
        # Same vertical command and saturation as TT1093.
        drive = np.clip((aim - self.e * speed) / (1 + self.e), -.04, .38)
        effective = (w[2] - drive) / (drive - v[2])
        # In the frictionless model, the velocity jump is along the normal.
        direction = (w[:2] - v[:2]) / (w[2] - v[2])
        self.hits.append([float(tick), v.tolist(), w.tolist(), tilt.tolist(),
                          direction.tolist(), float(drive), float(effective)])
        if self.online and 0 < effective < 1.35:
            # Fold one quarter of the discrepancy into the next inverse.
            # Both bounds come from the original sparse player's range.
            self.e += .25 * np.clip(effective - self.e, -.3, .3)
            self.bias = np.clip(self.bias + .25 * (tilt - self.bias - direction), -.04, .04)
            self.trials += 1
