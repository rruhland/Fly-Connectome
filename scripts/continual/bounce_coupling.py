"""Compare motion in several small regions around a paused ball."""
import cv2
import numpy as np

from .bounce_cadence import Boundary
from .bounce_detach import descent
from .bounce_smear import fingers, patch


# Fixed 16 px/radius patch from bounce_smear. The held center is (36,56).
# The tiles stop above the ball or run outside its left and right edges.
TILES = ((6,27,14,26),(53,27,14,26),
         (16,21,16,16),(29,22,14,15),(41,21,16,16),
         (10,33,13,13),(50,33,13,13),(19,28,12,11),(42,28,12,11),
         (10,10,17,17),(27,10,17,17),(44,10,17,17))


def transport(before,after,down,*,contrast=5.):
    """Estimate shared downward travel in radii. Missing texture gives no vote."""
    if before is None or after is None or not .25<down<3.5:
        return None
    a,top = before
    b,clip = after
    travel = 16*down
    votes = []
    for x,y,w,h in TILES:
        end = y+h
        y = max(y,top,clip)
        if end-y<8 or end+round(travel)>90:
            continue
        template = a[y:end,x:x+w]
        if template.std()<contrast:
            continue
        lo = max(clip,y-4)
        search = b[lo:end+round(travel)+6,x-4:x+w+4]
        scores = cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED).max(axis=1)
        idx = int(scores.argmax())
        step = idx+lo-y
        if not 4<=step<=1.42*travel or scores[idx]<.80:
            continue
        fixed = scores[:y-lo+1+int(max(2,.25*travel))]
        if scores[idx]-fixed.max()>.04:
            votes.append(step)
    if len(votes)<2:
        return None
    # Overlapping templates handle different grip widths. Require a
    # coherent peak instead of averaging hand and background motion.
    spread = max(2.,.12*travel)
    cluster = max(([s for s in votes if abs(s-d)<=spread] for d in votes),
                  key=lambda g:(len(g),np.median(g)))
    if len(cluster)<2:
        return None
    return float(np.median(cluster)/16.)


def contours(before,after,down):
    """Match horizontal contrast around the sides of smooth fingers."""
    if before is None or after is None:
        return None
    def edges(source):
        image,top = source
        return cv2.Sobel(image,cv2.CV_32F,1,0,ksize=3),top
    return transport(edges(before),edges(after),down)


class Coupling(Boundary):
    """Challenge a guarded release before the first joint command only."""
    def __init__(self,blade,timing,method="relative"):
        super().__init__(blade,timing,"guarded")
        if method not in ("extended","relative","strict","confirm","contour"):
            raise ValueError("Unknown hand check")
        self.method = method
        self.deferred = None
        self.challenges = []

    def restart(self,t):
        self.blocked.append(t)
        self.rejected = t
        self.rest = self.held = self.radius = self.anchor = self.previous = None
        self.last_wrist = self.grip = self.seed = self.baseline = self.initial = None
        self.pending = self.deferred = self.frame = self.wrist_color = self.color = None
        self.cue = None
        self.released = False
        self.history.clear()
        self.samples.clear()

    def observe(self,t,mark,wrist,blade):
        if self.released:
            return super().observe(t,mark,wrist,blade)
        frame = self.frame
        wt = self.timing[-1][0] if self.timing and self.timing[-1] is not None else None
        if self.deferred is not None:
            last,previous,grip = self.deferred
            self.deferred = self.frame = self.wrist_color = self.color = None
            if (wt is not None and wt>last and abs(wt-t)<=.05
                    and frame is not None and frame[0]==t
                    and descent(t,mark,wrist,blade,self.blade,self.rest,previous)):
                _,x,y,r,*_ = self.rest
                down = (mark[1]-y)/r
                step = transport(grip,patch(frame,x,y,r),down)
                if step is not None and step<.53*down and down-step>.85:
                    self.released,self.cue = True,"uncoupled"
                    self.previous = (t,*mark[:2])
                    return float((self.blade[1]-mark[1])*.020/self.radius-.026)
            self.restart(t)
            return None

        rest,grip = self.rest,self.grip
        value = super().observe(t,mark,wrist,blade)
        if (not self.released or rest is None or grip is None or mark is None
                or frame is None or frame[0]!=t or self.cue=="separated"):
            return value
        _,x,y,r,*_ = rest
        down = (mark[1]-y)/r
        if not .25<down<3.5:
            return value
        current = patch(frame,x,y,r)
        extended = down>=1.8 and fingers(grip,current,down)=="attached"
        step = None if self.method=="extended" else transport(grip,current,down)
        threshold = .60 if self.method in ("relative","contour") else .45
        if self.method=="contour" and not extended and (step is None or step<threshold*down):
            step = contours(grip,current,down)
        if not extended and (step is None or step<threshold*down):
            return value
        self.challenges.append((t,down,step))
        if (self.method=="confirm" and wt is not None and self.radius is not None
                and self.rest is not None and t-rest[0]<.14):
            self.deferred = wt,(t,tuple(mark)),grip
            self.released,self.cue = False,None
        else:
            self.restart(t)
        return None
