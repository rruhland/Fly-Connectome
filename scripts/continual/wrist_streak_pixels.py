"""CL1788. Estimate the vertical extent of an orange object's exposure streak."""
from math import sqrt


def extent(image, mark):
    """Use measured chroma, neither the simulation mask nor a predicted position."""
    import cv2
    import numpy as np

    if mark is None:
        return None
    x, y, r = mark
    x0, y0 = max(0, int(x-3*r)), max(0, int(y-4*r))
    patch = image[y0:int(y+4*r)+1, x0:int(x+3*r)+1]
    if not patch.size:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (6, 68, 70), (31, 255, 255))
    v, u = np.nonzero(mask)
    if not len(v):
        return None
    d2 = (u+x0-x)**2+(v+y0-y)**2
    k = d2.argmin()
    if d2[k] > r*r:
        return None
    _, groups = cv2.connectedComponents(mask)
    pick = groups[v, u] == groups[v[k], u[k]]
    if pick.sum() < 30:
        return None
    return sqrt(max(0., float(12*(v[pick].var()-u[pick].var()))))
