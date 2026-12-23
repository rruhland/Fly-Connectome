"""Recover a paddle outline when another red object touches its edge."""
import cv2
import numpy as np

from .bounce_desk import blade_contour, red_mask


def arcs(c):
    """Separate long visible arcs at deep indentations of the silhouette."""
    hull = cv2.convexHull(c, returnPoints=False)
    if hull is None or len(hull) < 4:
        return
    try:
        defects = cv2.convexityDefects(c, hull)
    except cv2.error:
        # Self-intersection can violate OpenCV's contour ordering assumption.
        return
    if defects is None:
        return
    indices = sorted(i for _, _, i, d in sorted(defects[:, 0], key=lambda x: -int(x[3]))[:5]
                     if d >= 5 * 256)
    if len(indices) < 2:
        return
    for start, end in zip(indices, indices[1:] + [indices[0]+len(c)]):
        if end - start >= 120:
            yield np.take(c, np.arange(start, end), axis=0, mode="wrap")


ANGLES = np.arange(64) * (np.pi/32)
UNIT = np.stack((np.cos(ANGLES), np.sin(ANGLES)))


def support(mask, center, shape):
    """Fraction of directions with red just inside and background outside."""
    values, vectors = np.linalg.eigh(shape)
    if values[0] < 1:
        return 0
    rim = (vectors * np.sqrt(values)) @ UNIT
    x, y = np.rint(center[:, None] + np.hstack((.85*rim, 1.15*rim))).astype(int)
    valid = (x>=0) & (x<mask.shape[1]) & (y>=0) & (y<mask.shape[0])
    inside, outside = np.split(mask[y.clip(0,mask.shape[0]-1),x.clip(0,mask.shape[1]-1)], 2)
    return int(np.count_nonzero(valid[:64] & valid[64:] & (inside>0) & (outside==0)))


def recover(mask, original):
    """Prefer a well-supported whole ellipse to any partial fit."""
    baseline = 0 if original[0] is None else support(mask, *original)
    if baseline >= 48:
        return original
    best = max(41, baseline+8)
    answer = original
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))
    candidates = cv2.findContours(closed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    for c in sorted(candidates,key=cv2.contourArea,reverse=True)[:6]:
        if cv2.contourArea(c)<1300:
            break
        x,y,w,h = cv2.boundingRect(c)
        if not 90<=w<=430 or h>1.3*w:
            continue
        for arc in arcs(c):
            xy,(a,b),theta = cv2.fitEllipse(arc)
            if not (95<b<325 and .14<a/b<.68 and len(arc)>1.12*b):
                continue
            t = np.deg2rad(theta)
            axes = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
            center = np.asarray(xy)
            shape = (axes * np.square([a/2,b/2])) @ axes.T
            extent = np.sqrt(np.diag(shape))
            if (extent[1]>.80*extent[0] or (center-extent<2).any()
                    or (center+extent>=np.array(mask.shape[::-1])-2).any()):
                continue
            score = support(mask,center,shape)
            if score>best:
                answer = center,shape
                best = score
    return answer


def rim_face(image):
    mask = red_mask(cv2.GaussianBlur(image,(5,5),0))
    return recover(mask,blade_contour(mask))
