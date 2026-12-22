"""Hand-eye fitting from blade centers, encoders and paired ball sightings."""
import numpy as np

from .bounce_survey import Lens, intersect


def tool(arm, q):
    """Local frame from the empirical rotary arm map, including gripper roll."""
    pose = arm.pose(q)[0]
    up = pose[3:]/np.linalg.norm(pose[3:])
    p = arm.sign[0]*q[0]
    a = arm.sign[1]*sum(q[1:4])
    front = np.array([-np.sin(p)*np.cos(a),np.cos(p)*np.cos(a),np.sin(a)])
    side = np.cross(front,up)
    side /= np.linalg.norm(side)
    return pose[:3], np.column_stack((side,np.cross(up,side),up))


def attach(lens, arm, q):
    center, axes = tool(arm,q)
    return Lens(lens.center,lens.rotation@axes.T,center+axes@lens.origin,lens.focal)


def centroid(lens, ball):
    # TT1050. The silhouette centroid is farther from the optical axis.
    offset = np.asarray(ball[:2])-lens.center
    slant = np.sqrt(1+offset@offset/lens.focal**2)
    return lens.center+offset/(1+(ball[2]/lens.focal)**2/slant)


def mono(lens, ball):
    """TT1061 sphere silhouette inversion in a learned pinhole frame."""
    uv = (np.asarray(ball[:2])-lens.center)/lens.focal
    area = (ball[2]/lens.focal)**2
    beta = area
    for _ in range(3):
        beta = area/np.sqrt(1+uv@uv/(1+beta))
    distance = .020*np.sqrt(1+1/beta)
    return lens.origin+lens.rotation.T@np.r_[uv/(1+beta),1.]*distance


def fit_wrist(arm, fixed, rows, shape):
    xyz, centers = [], []
    for q, left, wrist in rows:
        center, axes = tool(arm,q)
        xyz.append((mono(fixed,left)-center)@axes)
        centers.append(wrist[:2])
    first = Lens.fit(xyz, centers, shape)
    return Lens.fit(xyz,[centroid(first,b) for _,_,b in rows],shape)


def estimate(fixed, moving, left, wrist):
    table = None if left is None else mono(fixed,left)
    hand = None if wrist is None else mono(moving,wrist)
    if table is None or hand is None:
        combined = table if hand is None else hand
    else:
        combined = intersect((fixed,moving),(centroid(fixed,left),centroid(moving,wrist)))
    return dict(table=table,hand=hand,fused=combined)
