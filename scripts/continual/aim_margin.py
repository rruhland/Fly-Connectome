"""CL1898. Framing indication on a saved paddle detection. No device access."""
from math import atan, degrees, isfinite


def estimate(face):
    if face is None:
        return None
    x,y,r = map(float,face)
    if not all(map(isfinite,(x,y,r))) or not (0<r<x<640-r and 0<y<480):
        return None
    space = y*76/r
    goal = min(400.,380*r/76)
    shift = degrees(atan((goal-239.5)/540.)-atan((y-239.5)/540.))
    return dict(space_mm=space,warning=space<370,
                tilt=min(10.,max(0.,shift)) if space<370 else 0.)
