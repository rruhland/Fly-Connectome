"""CL1994. Public orientation evidence from a circle and unlabeled scene lines."""
from dataclasses import dataclass
from math import atan2

import numpy as np

from .ready_orientation import Reading, MISSING, detect, bearing


@dataclass(frozen=True, slots=True)
class Gravity:
    up: tuple
    count: int
    support: float
    span: float
    angular_error: float


def gravity(bgr, mark):
    """Intersect initially upright edge planes, allowing perspective convergence.

    Conditional on the physical edges being vertical. Their consistency alone
    cannot prove that condition.
    """
    import cv2
    if mark is None:
        return None
    h,w = bgr.shape[:2]
    f = 560. if w==640 else 245.
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if segments is None:
        return None
    a,b = segments[:,0,:2].astype(float),segments[:,0,2:].astype(float)
    lengths = np.linalg.norm(a-b,axis=1)
    mid = .5*(a+b)
    outside = np.linalg.norm((mid-mark.center)/[1.,.85],axis=1)>1.18*mark.radius
    keep = (lengths>35.) & (abs((a-b)[:,1])>.76*lengths) & outside
    idx = np.flatnonzero(keep)
    if len(idx)<4:
        return None
    idx = idx[np.argsort(-lengths[idx])][:24]
    weights = lengths[idx]
    center = (np.array([w,h])-1.)*.5
    def rays(p):
        return np.column_stack(((p[idx]-center)/f,np.ones(len(idx))))
    normals = np.cross(rays(a), rays(b))
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    # Exhaustive two-edge hypotheses. Require spread in image position.
    i,j = np.triu_indices(len(idx),1)
    pair = np.cross(normals[i],normals[j])
    length = np.linalg.norm(pair,axis=1)
    pair /= np.maximum(length[:,None],1.e-8)
    pair[pair[:,1]>0.] *= -1.
    valid = (length>.16) & (abs(pair[:,0])<.40) & (pair[:,1]<-.58)
    if not valid.any():
        return None
    candidates = pair[valid]
    residuals = np.abs(normals@candidates.T)
    scores = np.maximum(0.,1.-(residuals/.027)**2)
    best = np.argmax(weights@scores)
    up = candidates[best]
    for _ in range(3):
        residual = abs(normals@up)
        support = residual < .027
        if support.sum()<4:
            return None
        A = normals[support]*np.sqrt(weights[support,None])
        _,s,v = np.linalg.svd(A,full_matrices=False)
        up = v[-1] if v[-1,1]<0 else -v[-1]
        if s[1] < .09*s[0]:
            return None
    count = int(support.sum())
    fraction = float(weights[support].sum()/weights.sum())
    span = float(np.ptp(mid[idx[support],0])/w)
    if fraction<.58 or span<.30 or weights[support].sum()<.9*h:
        return None
    if abs(up[0])>.40 or up[1]>-.58:
        return None
    # Inter-edge dispersion. This does not account for common scene tilt.
    rms = float(np.sqrt(np.average((normals[support]@up)**2,weights=weights[support])))
    return Gravity(tuple(map(float,up)),count,fraction,span,rms)


def measured(mark, vertical, wrist=False):
    """Side views look across the paddle. A wrist view looks along the handle."""
    if mark is None or vertical is None:
        return MISSING
    up = np.array(vertical.up)
    right = np.array([-up[1], up[0], 0.])
    right /= np.linalg.norm(right)
    tangent = np.cross(up,right) if wrist else right
    pitch = atan2(float(tangent@mark.normal),float(up@mark.normal))
    if abs(pitch) > .42:
        return MISSING
    sigma = (.024 if wrist else .009)+vertical.angular_error/(vertical.span if wrist else 1.)
    return Reading(pitch,sigma,True)


def pair(a,b):
    if not a.present:
        return b
    if not b.present:
        return a
    if abs(a.tilt-b.tilt)>2.5*np.hypot(a.sigma,b.sigma):
        return MISSING
    u,v = 1/a.sigma**2,1/b.sigma**2
    return Reading((u*a.tilt+v*b.tilt)/(u+v),float(1./np.sqrt(u+v)),True)


def inspect(bgr):
    mark = detect(bgr)
    vertical = gravity(bgr,mark)
    return mark,vertical,measured(mark,vertical,bgr.shape[1]==480)


def camera_shift(before, after, a, b):
    """Estimate the in-plane rotation of static background between side images."""
    import cv2
    if a is None or b is None:
        return None
    images = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (before,after)]
    h,w = images[0].shape
    mask = np.ones((h,w),np.uint8)
    for mark in (a,b):
        x,y = map(round,mark.center)
        r = round(1.3*mark.radius)
        cv2.rectangle(mask,(0,y-r),(x+r,y+r),0,-1)
    points = cv2.goodFeaturesToTrack(images[0],160,.018,14, mask=mask)
    if points is None or len(points)<15:
        return None
    x,y = np.rint(points[:,0,:]).astype(int).T
    quality = cv2.cornerMinEigenVal(images[0],blockSize=3)
    points = points[quality[y,x]>.0001]
    if len(points)<15:
        return None
    kw = dict(winSize=(31,31),maxLevel=3)
    moved,valid,_ = cv2.calcOpticalFlowPyrLK(*images,points,None,**kw)
    returned,good,_ = cv2.calcOpticalFlowPyrLK(images[1],images[0],moved,None,**kw)
    ok = ((valid[:,0]>0)&(good[:,0]>0)&(np.linalg.norm(points-returned,axis=2)[:,0]<1.3))
    if ok.sum()<15:
        return None
    A = points[ok,0,:].astype(float)
    B = moved[ok,0,:].astype(float)
    # A small signed rotation is read from long matched displacements,
    # removing translation without assuming identical camera position.
    i,j = np.triu_indices(len(A),1)
    U,V = A[i]-A[j],B[i]-B[j]
    length = np.linalg.norm(U,axis=1)
    far = (length>.28*w)&(np.abs(length-np.linalg.norm(V,axis=1))<.15*length)
    if far.sum()<40:
        return None
    alpha = np.arctan2(U[:,0]*V[:,1]-U[:,1]*V[:,0],np.sum(U*V,axis=1))[far]
    turn = np.median(alpha)
    if abs(turn)>.40 or np.median(abs(alpha-turn))>.016:
        return None
    return float(turn)


def relative(before, after, a, b):
    """Signed change between two tilt readings. Neither needs a known angle."""
    rotation = camera_shift(before,after,a,b)
    if rotation is None:
        return MISSING
    return Reading(bearing(b)-bearing(a)-rotation,.015,True)
