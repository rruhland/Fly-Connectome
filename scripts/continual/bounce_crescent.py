"""Local color displacement below a held ball, for offline comparison."""
import cv2
import numpy as np

from .bounce_edge import Edge
from .bounce_smear import fingers, patch


def strip(image,transform,x,y,r):
    """Register a small search area in units of the measured ball radius."""
    if image is None or transform is None or r<10.:
        return None
    k = 10./r
    if transform.shape==(2,3):
        transform = np.vstack((transform,[0.,0.,1.]))
    warp = np.array([[k,0.,30.-k*x],[0.,k,6.-k*y],[0.,0.,1.]])@transform
    if not np.isfinite(warp).all() or abs(np.linalg.det(warp))<1.e-8:
        return None
    corners = np.linalg.solve(warp,[[0.,60.,0.,60.],[0.,0.,76.,76.],[1.]*4])
    if min(corners[2])<=1.e-6:
        return None
    uv = corners[:2]/corners[2]
    if np.any(uv<1.) or np.any(uv>=np.array(image.shape[1::-1])[:,None]-1):
        return None
    return cv2.warpPerspective(image,warp,(61,77)).astype(np.float32)


def displaced(before,after):
    """Estimate the new silhouette from pixels changing toward the held color."""
    if before is None or after is None:
        return None
    # Side margins measure the change in ambient gain. Avoid using the ball
    # or a moving hand for this estimate.
    a,b = (np.hstack((p[13:,:8],p[13:,-8:])).mean(axis=(0,1)) for p in (before,after))
    gain = b/np.maximum(a,8.)
    if min(gain)<.31 or max(gain)>2.25:
        return None
    current = after[13:,9:52]
    bg = np.minimum(before[13:,9:52]*gain,255.)
    color = np.minimum(before[2:10,26:35].mean(axis=(0,1))*gain,255.)
    delta = current-bg
    vector = color-bg
    power = (vector*vector).sum(axis=2)
    frac = (delta*vector).sum(axis=2)/np.maximum(power,1.)
    error = delta-frac[:,:,None]*vector
    # A mixed exposure should lie near the segment from the old background
    # to the held color even when no solid circle is visible.
    valid = ((power>34.**2)&(frac>.16)&(frac<1.4)&
             ((error*error).sum(axis=2)<14.**2+.035*power))
    w = np.where(valid,np.minimum(frac,1.),0.)
    rows,cols = w.sum(axis=1),w.sum(axis=0)
    mass = float(rows.sum())
    if not 75.<mass<425.:
        return None
    u = float(cols@np.arange(-21,22)/mass)
    v = float(rows@np.arange(7,71)/mass)
    width = np.sqrt(float(cols@(np.arange(-21,22)-u)**2/mass))
    if not 2.8<width<7. or abs(u)>5.+.16*v:
        return None
    # Overlapping silhouettes expose only a crescent. For a short fall
    # its area is approximately diameter times vertical displacement.
    step = mass/200. if v<=15 else min(v/10.,max(mass/200.,(v-5.)/10.))
    if v>21.:
        step = v/10.
    return step,mass,width


class Fall(Edge):
    """Require dated wrist motion and local independent evidence on the table."""
    def __init__(self,blade,timing,rule="gap",**options):
        super().__init__(blade,timing=timing,**options)
        if rule not in ("gap","wide","free","strict"):
            raise ValueError("Unknown local comparison")
        self.rule = rule
        self.seed = None
        self.searches = []

    def observe(self,t,mark,wrist,blade):
        frame,color,held = self.frame,self.color,self.rest
        pending = self.pending is not None
        result = super().observe(t,mark,wrist,blade)
        if self.released or pending or self.pending is not None or self.rest is None:
            self.seed = None
            return result
        if frame is None or frame[0]!=t or color is None or blade is None:
            return result
        when,x,y,r,by,(u,v,a) = self.rest
        clock = self.timing[-1] if self.timing else None
        if when==t:
            self.seed = when,strip(color,frame[2],x,y,r),patch(frame,x,y,r),clock
            return result
        if (self.seed is None or held is None or self.seed[0]!=when or clock is None
                or wrist is None or abs(t-clock[0])>.055 or not .015<t-when<.196
                or self.seed[3] is not None and clock[0]<=self.seed[3][0]
                or abs(blade[1]-by)>.25*r or abs(wrist[0]-u)>.6*a
                or not .60*a<wrist[2]<1.45*a or self.radius is None):
            return result
        wd = (wrist[1]-v)/a
        if not .28<wd<5.6:
            return result
        nearby = (mark is not None and abs(mark[0]-x)<.65*r and
                  -.35*r<mark[1]-y<6*r and .60*r<mark[2]<1.5*r)
        if nearby and self.rule in ("gap","strict"):
            return result
        fit = displaced(self.seed[1],strip(color,frame[2],x,y,r))
        if fit is None:
            return result
        down,mass,width = fit
        support = fingers(self.seed[2],patch(frame,x,y,r),down)
        self.searches.append([round(t,5),down,mass,width,wd,support])
        if (not .49<down<5.4 or not .32*down<wd<1.8*down+.25
                or not .21<down*.020/(t-when)<2.7 or self.blade[1]-y<(down+2.3)*r
                or nearby and abs((mark[1]-y)/r-down)>.45
                or support=="attached" or self.rule!="free" and support!="separate"
                or self.rule=="strict" and down<1.1):
            return result
        self.released = True
        self.cue = "local"
        return float((self.blade[1]-y-down*r)*.020/self.radius-.026)
