"""Alternative low-point measurement. No simulator or absolute color assumptions."""
import numpy as np

from . import isolation119 as base


_Y, _X = np.mgrid[-56:29, -56:57].astype(np.float32)/16.
_BORDER = (np.abs(_X) > 2.75) & (_Y > -3.)
_CORE = (_X**2 + _Y**2 < .55**2)
_OUTSIDE = (((np.abs(_X) >= 1.375) | (_Y <= -2.625))
            & (np.abs(_X) <= 2.5) & (_Y >= -3.25) & (_Y <= 1.625))


def measure(before, after, x, y, radius):
    import cv2
    h, w = before.bgr.shape[:2]
    if (not 7. <= radius <= 80. or min(x, w-1-x, y) < 3.5*radius
            or y+1.75*radius > h-1):
        return None
    u, v = x+_X*radius, y+_Y*radius
    def crop(image):
        return cv2.remap(image.bgr, u, v, cv2.INTER_LINEAR).astype(np.float32)
    earlier, current = crop(before), crop(after)
    gain = np.median((current[_BORDER]+8.)/(earlier[_BORDER]+8.), axis=0)
    delta = cv2.GaussianBlur(current-(earlier+8.)*gain+8., (5, 5), 1.)
    # Motion blur changes the fraction of the exposure occupied by the
    # ball. Ignore differences in that direction only near its centerline.
    direction = np.median(delta[_CORE], axis=0)
    direction /= max(1., float(np.linalg.norm(direction)))
    projection = np.einsum("ijk,k->ij", delta, direction)
    square = np.einsum("ijk,ijk->ij", delta, delta)
    streak = (projection > 0.) & (projection**2 > .72*square) & (np.abs(_X) < 2.)
    a, b, c = cv2.split(cv2.convertScaleAbs(delta))
    contrast = cv2.max(a, cv2.max(b, c))
    extra = _OUTSIDE & ~streak
    strong = np.count_nonzero(extra & (contrast > 16))
    weak = np.count_nonzero(extra & (contrast > 8))
    area = max(strong, weak/4.)/256.
    center = float(np.mean(contrast[_CORE] > 30))
    return base.Patch(after.stamp, before.stamp, radius, center, area,
                      int(round(128*float(max(abs(gain-1.))))))


class Observer(base.Observer):
    test = staticmethod(measure)
