"""CL1810. Public image only. Tangent of the largest orange region."""
from math import hypot, pi, sqrt

import numpy as np

from .wrist_streak_pixels import extent


def measure(image):
    """Replicate the CL1788 component, restricting coordinate extraction to its box."""
    import cv2
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (6, 68, 70), (31, 255, 255))
    n, labels, sizes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    missing = dict(mark=None, extent=None, slope=None)
    if n == 1:
        return missing
    k = int(sizes[1:, cv2.CC_STAT_AREA].argmax())+1
    x, y, w, h, area = map(int, sizes[k])
    if area < 300:
        return missing
    v, u = np.nonzero(labels[y:y+h, x:x+w] == k)
    v, u = v+y, u+x
    b, _, r = image[v, u].astype(float).T
    wt = np.maximum(0., r-b)
    if not wt.sum():
        return missing
    mark = [float(np.average(z, weights=wt)) for z in (u, v)] + [sqrt(area/pi)]
    a, b = u-mark[0], v-mark[1]
    delta = float(wt @ (b*b-a*a))
    xy = float(2*(wt @ (a*b)))
    # The major axis is unoriented. Only a measured descent can fix its sign.
    slope = xy/(delta+hypot(delta, xy)) if delta > 0. else None
    return dict(mark=mark, extent=extent(image, mark), slope=slope)
