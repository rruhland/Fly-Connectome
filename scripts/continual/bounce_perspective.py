"""Fit a modest table camera turn without a calibrated lens or marked table."""
import cv2
import numpy as np

from .bounce_scene import Scene, IDENTITY


def errors(matrix,src,dst):
    xy = src@matrix[:2,:2].T+matrix[:2,2]
    if len(matrix)==3:
        xy /= (src@matrix[2,:2]+matrix[2,2])[:,None]
    return np.linalg.norm(xy-dst,axis=1)


def constrained(observed,reference,center,inliers):
    """A similarity plus two perspective terms in centered coordinates."""
    scale = center[0]
    x,y = ((observed-center)/scale).T
    u,v = ((reference-center)/scale).T
    one,zero = np.ones_like(x),np.zeros_like(x)
    design = np.stack((np.column_stack((x,-y,one,zero,-x*u,-y*u)),
                       np.column_stack((y,x,zero,one,-x*v,-y*v))),axis=1)
    target = np.column_stack((u,v))
    weight = inliers.astype(float)
    for _ in range(3):
        mat = (design*weight[:,None,None]).reshape(-1,6)
        fit = np.linalg.lstsq(mat,(target*weight[:,None]).ravel(),rcond=None)[0]
        residual = np.linalg.norm(design@fit-target,axis=1)*scale
        weight = np.maximum(0.,1.-(residual/1.65)**2)
    a,b,c,d,g,h = fit
    local = np.array([[a,-b,c],[b,a,d],[g,h,1.]])
    pixels = np.array([[scale,0.,center[0]],[0.,scale,center[1]],[0.,0.,1.]])
    return pixels@local@np.linalg.inv(pixels)


class Perspective(Scene):
    def __init__(self,method="constrained"):
        super().__init__()
        self.method = method

    def _fit(self,observed,reference):
        baseline = super()._fit(observed,reference)
        if len(observed)<18 or (baseline is not None and np.array_equal(baseline,IDENTITY)):
            return baseline
        src,dst = np.asarray(observed,float),np.asarray(reference,float)
        if baseline is not None:
            similarity = baseline.copy()
            similarity[:,2] *= .5
            prior = errors(similarity,src,dst)
            if np.median(prior)<.35:
                return baseline
        else:
            prior = np.full(len(observed),np.inf)
        h,mask = cv2.findHomography(src,dst,cv2.RANSAC,1.45,maxIters=350)
        if h is None or not np.isfinite(h).all() or mask.sum()<max(16,len(src)*.45):
            return baseline
        center = self.corners[:2,3]/4
        if self.method!="full":
            h = constrained(src,dst,center,mask.ravel()>0)
        if not np.isfinite(h).all() or abs(h[2,2])<1.e-6:
            return baseline
        h /= h[2,2]
        corners = self.corners.copy().astype(float)
        corners[:2] *= .5
        den = h[2]@corners
        if den.min()<.70 or den.max()>1.40:
            return baseline
        error = errors(h,src,dst)
        valid = error<1.45
        if valid.sum()<max(16,.45*len(src)) or np.any(np.ptp(dst[valid],axis=0)<.55*center):
            return baseline
        cost = lambda e:np.mean(np.minimum(e,2.)**2)
        if cost(error)>.78*cost(prior):
            return baseline
        xy = (h@np.r_[center,1.])
        linear = (h[:2,:2]-np.outer(xy[:2]/xy[2],h[2,:2]))/xy[2]
        if (abs(linear[0,1])>.22 or linear[0,0]<.7 or np.linalg.det(linear)<=0 or
                np.max(abs(np.linalg.svd(linear,compute_uv=False)-1.))>.23):
            return baseline
        h[:2,2] *= 2.
        h[2,:2] /= 2.
        return h


def histogram(gray):
    bins = cv2.calcHist([gray],[0],None,[256],[0,256]).ravel()
    return (np.cumsum(bins)-.5*bins)/gray.size


class Relight(Perspective):
    """Estimate a monotone brightness change for background tracking only."""
    def _set(self,gray):
        self.levels = histogram(gray)
        return super()._set(gray)

    def _tracking_image(self,gray):
        levels = histogram(gray)
        if np.abs(levels-self.levels).sum()<9.:
            return gray
        lut = np.clip(np.searchsorted(self.levels,levels),0,255).astype(np.uint8)
        return cv2.LUT(gray,lut)
