"""CL1582. Side-camera exposure travel in held ball radii."""
from math import sqrt
import numpy as np


def travel(image, ball, radius):
    """Use moments of orange chroma. No camera settings or motion labels."""
    if ball is None or radius is None:
        return None
    if radius <= 0:
        raise ValueError('Expected positive radius')
    u, v = ball[:2]
    height, width = image.shape[:2]
    left, right = max(0, round(u-1.6*radius)), min(width, round(u+1.6*radius))
    top, bottom = max(0, round(v-3.5*radius)), min(height, round(v+3.5*radius))
    if right <= left or bottom <= top:
        return None
    b, g, r = np.moveaxis(image[top:bottom, left:right].astype(np.int16), 2, 0)
    w = (np.minimum(g-b, r-g)-14).clip(0)
    mass = float(w.sum())
    if mass < 1.:
        return None

    def variance(axis):
        p = w.sum(axis)/mass
        x = np.arange(len(p), dtype=float)
        return p@((x-p@x)**2)

    return sqrt(12*max(0., variance(1)-variance(0)))/radius
