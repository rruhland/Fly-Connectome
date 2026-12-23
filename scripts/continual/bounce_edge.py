"""Estimate early downward motion from the lower edge of a held ball."""
import cv2
import numpy as np

from .bounce_carry import context, evidence, replay_events
from .bounce_detach import Detach


def edge(image, transform, x, y, radius):
    """Return edge center and width, in ball radii, along the gravity axis."""
    if (image is None or transform is None or radius<10 or
            image.ndim!=3 or image.shape[2]!=3):
        return None
    scale = 24./radius
    to_patch = np.array([[scale,0.,8.-x*scale],[0.,scale,-y*scale],[0.,0.,1.]])
    if transform.shape==(2,3):
        transform = np.vstack((transform,[0.,0.,1.]))
    matrix = to_patch@transform
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1.e-8:
        return None
    corners = np.linalg.solve(matrix,[[0.,16.,0.,16.],[0.,0.,63.,63.],[1.]*4])
    if not (np.all(corners[2]>1.e-6) or np.all(corners[2]<-1.e-6)):
        return None
    xy = corners[:2]/corners[2]
    if np.any(xy<1.) or np.any(xy>=np.array(image.shape[1::-1])[:,None]-1):
        return None
    line = cv2.warpPerspective(image,matrix,(17,64)).mean(axis=1)
    # Normalize each exposure independently, including dark-on-light balls.
    far = np.mean(line[-6:],axis=0)
    contrast = np.mean(line[:8],axis=0)-far
    power = float(contrast@contrast)
    if power<35.**2:
        return None
    alpha = (line-far)@contrast/power
    if alpha.min()<-.25 or alpha.max()>1.25 or np.sum(abs(np.diff(alpha)))>2.5:
        return None
    high,middle,low = (alpha[:,None]>np.array([.85,.50,.15])).sum(axis=0)/24.
    return float(middle),float(low-high),contrast/np.sqrt(power)


def signature(held, frame, mark, initial, color):
    if held is None or frame is None or initial is None:
        return None
    match = evidence(held,frame,mark)
    if match is None:
        return None
    _,(x,y,r),_ = held
    current = edge(color,frame[2],x,y,r)
    if current is None or initial[2]@current[2]<.7:
        return None
    strip = context(frame[1],frame[2],x,y,r)
    # Look for a retreat of the patch nearest the ball, up to 14/12
    # of a radius. A stationary wall is not evidence of a hand opening.
    scores = cv2.matchTemplate(strip,held[2][14:,2:-2],cv2.TM_CCOEFF_NORMED).max(axis=1)
    return dict(match,advance=round(current[0]-initial[0],4),
                shift=int(scores.argmax())-14,score=round(float(scores.max()),4),
                margin=round(float(scores[:-3].max()-scores[-3:].max()),4),
                width=round(current[1]-initial[1],4))


FIELDS = {"stamp","source","down","contrast","fixed","moving"}


def jump(t,rest,mark,wrist):
    """Ignore an isolated downward jump from a recent stationary lock.

    Allow a radius of localization error, initial speed of 250 mm/s and
    16 m/s² acceleration. This short-window heuristic never predicts a
    contact or interpolates through a long gap. Keep corroborated motion.
    """
    if rest is None or mark is None:
        return False
    when,_,y,r,_,(u,v,a) = rest
    dt = t-when
    if not 0.<dt<=.075:
        return False
    limit = max(2.3,1.+(.25*dt+8.*dt**2)/.020)
    if mark[1]-y<=limit*r:
        return False
    return (wrist is None or not .78*r<=mark[2]<=1.28*r or
            (abs(wrist[0]-u)<.45*a and abs(wrist[1]-v)<.25*a and .78*a<wrist[2]<1.28*a))


def recorded(rows):
    """Validate image summaries independently of the activation decision."""
    limits = dict(advance=(-2.67,2.67),width=(-2.67,2.67),score=(-1.,1.),
                  margin=(-2.,2.),shift=(-14,0))
    if not isinstance(rows,list):
        raise ValueError("Invalid edge history")
    for row in rows:
        if (not isinstance(row,dict) or set(row)!=FIELDS|limits.keys()
                or type(row["shift"]) is not int
                or any(type(row[k]) not in (int,float) or not lo<=row[k]<=hi
                       for k,(lo,hi) in limits.items())):
            raise ValueError("Invalid edge observation")
    replay_events([{k:r[k] for k in FIELDS} for r in rows])
    return {r["stamp"]:r for r in rows}


class Edge(Detach):
    """Supplement normal release on a streak with fixed or retreating texture."""
    def __init__(self,blade,*,timing=None,mode="relative",replay=None,checks=None,edges=None,
                 enabled=True,filter_jumps=True):
        super().__init__(blade,timing=timing,replay=replay,checks=checks)
        if (replay is None)!=(edges is None):
            raise ValueError("Expected both context and edge observations")
        self.saved = None if edges is None else recorded(edges)
        self.mode = mode
        self.enabled = enabled
        self.filter_jumps = filter_jumps
        self.skipped = []
        self.expected_skips = None
        self.initial = self.current = self.color = None
        self.edges = []

    def observe(self,t,mark,wrist,blade):
        if (self.filter_jumps and not self.released and self.pending is None
                and jump(t,self.rest,mark,wrist)):
            self.skipped.append(t)
            mark = None
        if not self.enabled:
            self.color = None
            return super().observe(t,mark,wrist,blade)
        self.current = self.frame if self.frame is not None and self.frame[0]==t else None
        result = super().observe(t,mark,wrist,blade)
        if not self.released and self.rest is not None and self.rest[0]==t:
            self.initial = None
            if self.held is not None and self.current is not None:
                self.initial = edge(self.color,self.current[2],*self.held[1])
        self.current = self.color = None
        return result

    def verify(self):
        super().verify()
        if self.expected_skips is not None and self.skipped!=self.expected_skips:
            raise ValueError("Unmatched jump history")
        if self.saved is not None and self.edges!=list(self.saved.values()):
            raise ValueError("Unmatched edge observations")

    def departure(self,t,prev,mark,wrist,blade):
        normal = super().departure(t,prev,mark,wrist,blade)
        if normal is not None or not self.enabled:
            return normal
        when,x,y,r,by,_ = self.rest
        dt = t-prev[0]
        down = (mark[1]-y)/r
        shift = (blade[1]-by)/r
        if not (.015<dt<.10 and t-when<.115 and .25<down<.9 and down-shift>.22
                and abs(shift)<.26 and abs(mark[0]-x)<.36*r and .76<mark[2]/r<1.35
                and abs(prev[2]-y)<.24*r and self.blade[1]-mark[1]>3.5*r
                and .020*(mark[1]-prev[2])/r/dt>.09):
            return None
        if self.saved is None:
            row = signature(self.held,self.current,mark,self.initial,self.color)
        else:
            row = self.saved.get(t)
            if row is not None and (row["source"]!=when or abs(row["down"]-down)>.000051):
                raise ValueError("Edge does not match held position")
        if row is None:
            return None
        self.edges.append(row)
        if self.challenge(row):
            return None
        if row["advance"]<.20 or abs(row["advance"]-down)>.24:
            return None
        if self.mode!="context" and row["width"]<.14:
            return None
        retreat = row["shift"]<=-4 and row["score"]>=.90 and row["margin"]>=.01
        fixed = row["fixed"]>=.997 and row["shift"]==0 and row["margin"]<-.08
        if self.mode!="blur" and not (row["contrast"]>=3. and
                                      (retreat or (fixed and self.mode!="retreat"))):
            return None
        if self.replay is not None and self.replay.get(t)!={k:row[k] for k in FIELDS}:
            raise ValueError("Edge does not match release context")
        return "edge"
