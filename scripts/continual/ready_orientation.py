"""CL1994. Unoccupied Ready estimate on an approximately level side camera.

All angles are radians. Only unannotated native detector images or their raw
ellipse marks enter. Without a reference, camera roll and paddle tilt can be
confounded. This observation is not a clearance signal or a movement request.
"""
from dataclasses import dataclass
from math import asin, atan, isfinite, sqrt

import numpy as np


@dataclass(frozen=True, slots=True)
class Reading:
    tilt: float
    sigma: float
    present: bool


@dataclass(frozen=True, slots=True)
class Ellipse:
    raw: float
    normal: tuple
    radius: float
    center: tuple


SIGMA = .007  # Conditional on the near-level CL1958 side family.
MISSING = Reading(0., .25, False)


def ellipse(center, shape, width=640, height=480, focal=560.):
    """Recover the camera-frame normal of the upward-facing circular surface."""
    if center is None or shape is None:
        return None
    center, shape = np.asarray(center, float), np.asarray(shape, float)
    if (center.shape!=(2,) or shape.shape!=(2,2) or not np.isfinite(center).all()
            or not np.isfinite(shape).all() or not np.allclose(shape,shape.T)
            or not isfinite(focal) or focal<=0.):
        return None
    axes, directions = np.linalg.eigh(shape)
    if not (45**2 < axes[-1] < 178**2 and .01*axes[1] < axes[0] < .84**2*axes[1]):
        return None
    x,y = directions[:,-1]
    if abs(x)<1.e-6:
        return None
    c = (center-(np.array([width,height])-1.)*.5)/focal
    # Rays of the rim satisfy q^T A q = 0. On the circle plane the two
    # orthogonal tangent directions have equal quadratic coefficients.
    # The middle eigenvector is one such tangent. In the plane of the other
    # two eigenvectors this fixes the possible coefficients of the normal.
    B = np.linalg.inv(shape)*focal**2
    a = np.empty((3,3))
    a[:2,:2] = B
    a[:2,2] = a[2,:2] = -B@c
    a[2,2] = c@B@c-1.
    (lo, mid, hi), v = np.linalg.eigh(a)
    if not lo<0.<mid<hi:
        return None
    up = v[:,2]*sqrt((hi-mid)/(hi-lo))
    front = v[:,0]*sqrt((mid-lo)/(hi-lo))
    if up[1]>0.:
        up = -up
    if front@np.r_[c,1.]>0.:
        front = -front
    n = up+front
    if n[1]>=0. or n@np.r_[c,1.]>=0.:
        return None
    return Ellipse(atan(y/x),tuple(map(float,n)),sqrt(axes[-1]),tuple(map(float,center)))


def detect(bgr):
    """Measure the side or already rotated wrist image, using assumed focal length."""
    from .desk_marks import black_face
    if bgr is None or bgr.dtype!=np.uint8 or bgr.shape not in ((480,640,3),(640,480,3)):
        return None
    h,w = bgr.shape[:2]
    return ellipse(*black_face(bgr), w, h, 560. if w==640 else 245.)


def bearing(mark):
    return asin(mark.normal[0]) if mark is not None else None


def estimate(frames, blade, images=None):
    """CL1965 batch callback. Apply only under a known near-level side mount."""
    if images is None or not frames or blade is None:
        return MISSING
    ready = images.empty_side
    if ready is None or not ready.stamp<=ready.processed<frames[0].stamp:
        return MISSING
    return from_empty(ready, blade, frames[0].stamp)


def from_empty(ready, blade, now):
    """Use one known empty side Image and measured blade, available by now."""
    if (ready is None or blade is None or len(blade)!=3 or not all(map(isfinite,blade))
            or not isfinite(now) or not ready.stamp <= ready.processed <= now
            or ready.bgr is None or ready.bgr.shape!=(480,640,3)):
        return MISSING
    if not 45.<blade[2]<178.:
        return MISSING
    mark = detect(ready.bgr)
    if mark is None or abs(mark.radius-blade[2])>.15*blade[2]:
        return MISSING
    return Reading(bearing(mark), SIGMA, True)
