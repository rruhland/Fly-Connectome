"""An image-space suggestion for dropping above a stationary, level paddle."""
import numpy as np

from .bounce_guide import guide
from .bounce_outline import normal


def inclination(blade,rows,*,parallel=False):
    """Project a level face normal into the camera view. No depth estimate."""
    x,y,r = blade
    slopes = []
    for row in rows[-10:]:
        c,m = row.get("blade"),row.get("shape")
        if c is None or m is None:
            continue
        n = normal(c,m,None if parallel else 600.)
        if n is None or np.linalg.norm(np.asarray(c)-[x,y])>6.:
            continue
        if abs(np.sqrt(np.linalg.eigvalsh(m)[1])-r)>.08*r:
            continue
        direction = n[:2].copy()
        if not parallel:
            direction -= n[2]*(np.asarray(c)-[320.,240.])/600.
        if direction[1]<-.6:
            slopes.append(float(-direction[0]/direction[1]))
    if len(slopes)<3:
        return None
    slope = float(np.median(slopes))
    if abs(slope)>.30 or np.max(np.abs(np.asarray(slopes)-slope))>.045:
        return None
    return slope


def aim(blade,height,rows,*,gain=1.,parallel=False):
    """Shift only the initial display ring. Keep the old hint if uncertain."""
    ring = guide(blade,height)
    if ring is None:
        return None
    slope = inclination(blade,rows,parallel=parallel)
    if slope is None:
        return ring
    u,v,radius = ring
    u += gain*slope*(blade[1]-v)
    if not radius<u<640-radius:
        return ring
    return u,v,radius


def axes(blade,slope):
    """Rotate the projected up direction to image up around the held blade."""
    if slope is None:
        return None
    if not np.isfinite(slope) or abs(slope)>.30:
        raise ValueError("Unresolved up direction")
    center = np.asarray(blade[:2],float)
    rotate = np.array([[1.,slope],[-slope,1.]])/np.hypot(1.,slope)
    matrix = np.eye(3)
    matrix[:2,:2] = rotate
    matrix[:2,2] = center-rotate@center
    return matrix


def reframe(marks,matrix):
    """Transform all registered table observations together, leaving pixels intact."""
    if matrix is None:
        return marks
    new = marks.copy()
    rotation = matrix[:2,:2]
    for k in ("blade","ball"):
        if marks.get(k) is not None:
            item = np.array(marks[k],dtype=float)
            item[:2] = rotation@item[:2]+matrix[:2,2]
            new[k] = item
    if marks.get("shape") is not None:
        new["shape"] = rotation@marks["shape"]@rotation.T
    transform = marks.get("transform")
    if transform is not None:
        if transform.shape==(2,3):
            transform = np.vstack((transform,[0.,0.,1.]))
        new["transform"] = matrix@transform
    return new
