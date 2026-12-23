"""Camera-relative face measurements for a near-circular paddle seen from above."""
import cv2
import numpy as np

from .bounce_desk import blade_contour, red_mask
from .bounce_rim import recover


def normal(center,shape,focal=600.):
    """Estimate a unit normal in 640x480 camera axes (right, down, forward).

    Assume the visible face points up the image and toward the observer.
    The default focal length is a rough prior in pixels. Passing None uses
    parallel projection. A single outline cannot identify gravity or resolve
    a flipped blade. Use only on a stationary registered camera view.
    """
    if center is None or shape is None:
        return None
    c,m = np.asarray(center,float),np.asarray(shape,float)
    if (c.shape!=(2,) or m.shape!=(2,2) or not np.isfinite(c).all() or
            not np.isfinite(m).all() or not np.allclose(m,m.T)):
        return None
    if focal is not None and not (np.isfinite(focal) and focal>0.):
        raise ValueError("Expected a positive focal length")
    xy = np.zeros(2) if focal is None else (c-[320.,240.])/focal
    j = np.column_stack((np.eye(2),-xy))
    eigen,basis = np.linalg.eigh(j@j.T)
    white = (basis/np.sqrt(eigen))@basis.T
    # In this orthonormal ray frame, a projected unit circle has squared
    # half-axes 1 and (normal dot viewing direction)^2, up to image scale.
    values,axes = np.linalg.eigh(white@m@white)
    if values[0]<=0. or values[1]<=0.:
        return None
    ratio = np.sqrt(values[0]/values[1])
    if not .10<ratio<.80 or abs(axes[1,0])<.5:
        return None
    minor = axes[:,0]*(-1 if axes[1,0]>0 else 1)
    ray = np.r_[xy,1.]
    return np.sqrt(1.-ratio**2)*(j.T@white@minor)-ratio*ray/np.linalg.norm(ray)


def separation(a,b):
    """Shortest angle in degrees between two recovered face directions."""
    if a is None or b is None:
        return None
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)))


def outlines(image):
    """Keep multiple disjoint red components, even if the largest is stationary."""
    mask = red_mask(cv2.GaussianBlur(image,(5,5),0))
    first = recover(mask,blade_contour(mask))
    result = [] if first[0] is None else [first]
    contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:5]:
        if cv2.contourArea(c)<750:
            break
        if any(cv2.pointPolygonTest(c,tuple(center),False)>=0 for center,_ in result):
            continue
        x,y,w,h = cv2.boundingRect(c)
        if w<88 or min(x,y,mask.shape[1]-x-w,mask.shape[0]-y-h)<2:
            continue
        patch = np.zeros((h+8,w+8),np.uint8)
        cv2.drawContours(patch,[c],0,255,-1,offset=(4-x,4-y))
        center,m = recover(patch,blade_contour(patch))
        if center is not None:
            result.append((center+[x-4,y-4],m))
    return result


def match(first,second,lift=None,*,preference=0.):
    """Associate by approximate scale and observed upward travel in meters."""
    best,cost = None,1.
    for i,(a,ma) in enumerate(first):
        for j,(b,mb) in enumerate(second):
            ra,rb = [np.sqrt(np.linalg.eigvalsh(m)[1]) for m in (ma,mb)]
            dx,dy = (b-a)/(.5*(ra+rb))
            ratio = abs(np.log(ra/rb))
            if ratio>.2 or abs(dx)>.7 or abs(dy)>1.:
                continue
            residual = max(0.,abs(dy)-.7) if lift is None else abs(dy+lift/.076)
            loss = residual+ratio+.08*abs(dx)+preference*((i>0)+(j>0))
            if loss<cost:
                best,cost = ((a,ma),(b,mb)),loss
    return best
