"""Camera-local release suggestion from the held face, independent of control."""
import numpy as np


def suggested_height(rows):
    """Use the observed camera period rather than the requested exposure."""
    stamps = [r["stamp"] for r in rows[-10:]]
    if len(stamps)>=4 and np.median(np.diff(stamps))>1/24:
        return .23
    return .20


def guide(blade,height):
    """Projected orange ball center, leaving room for the ball and fingertips."""
    x,y,r = blade
    # The measured face is approximately 152 mm across. The center of
    # the ball at contact is 26 mm above the blade reference.
    target = max(.68*r,y-r*(height+.026)/.076)
    if y-target<1.95*r:
        return None
    return x,target,r*.020/.076


def preview_ring(ring,marks,shape):
    """Undo the table registration only for drawing on the current preview."""
    if ring is None or ring[0]!=marks.get("scene"):
        return None
    transform = marks.get("transform")
    if transform is None:
        return None
    matrix = np.asarray(transform)
    x,y,r = ring[1]
    if matrix.shape==(3,3):
        from .bounce_scene import local_map
        try:
            (u,v),j = local_map(np.linalg.inv(matrix),(x,y))
        except (ValueError,np.linalg.LinAlgError):
            return None
        scale = np.sqrt(abs(np.linalg.det(j)))
        if not .6<scale<1.6:
            return None
        radius = r*scale
    else:
        linear = matrix[:,:2]
        scale = np.linalg.norm(linear[0])
        if not .78<=scale<=1.26 or abs(np.linalg.det(linear))<.5:
            return None
        u,v = np.linalg.solve(linear,[x,y]-matrix[:,2])
        radius = r/scale
    if not (radius<u<shape[1]-radius and radius<v<shape[0]-radius):
        return None
    return round(u),round(v),round(radius)
