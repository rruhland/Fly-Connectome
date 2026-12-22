"""Learn the ball's next descending offset from public, ordered exchanges."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .bounce_contact import _arc
from .bounce_impact import Watch


@dataclass(frozen=True)
class Descent:
    issued: float
    contact: float
    offset: np.ndarray
    velocity: np.ndarray
    feedback: tuple
    command: tuple
    delayed: tuple

    def features(self,mode):
        vectors = [[1.,0.],[0.,1.],self.offset/.04,self.velocity/.15]
        if mode!="ball":
            vectors.extend(self.feedback)
        if mode in ("full","delayed"):
            vectors.extend(self.command if mode=="full" else self.delayed)
        x = np.array(vectors,dtype=float)
        if x.shape!=(ReturnFit.SIZE[mode],2) or not np.isfinite(x).all():
            raise ValueError("Invalid horizontal evidence")
        return x/np.maximum(1.,np.linalg.norm(x,axis=1,keepdims=True)/4.)


class ReturnFit:
    """Both horizontal directions share scalar responses to vector inputs."""
    SIZE = dict(ball=4,feedback=7,full=10,delayed=10)

    def __init__(self,mode="full"):
        self.mode = mode
        self.gram = 4.*np.eye(self.SIZE[mode])
        self.rhs = np.zeros(len(self.gram))
        self.count = 0

    def predict(self,point):
        return point.offset+np.linalg.solve(self.gram,self.rhs)@point.features(self.mode)

    def learn(self,point,offset):
        label = np.asarray(offset,float)
        if label.shape!=(2,) or not np.isfinite(label).all():
            raise ValueError("Expected a measured return")
        x = point.features(self.mode)
        self.gram += x@x.T
        self.rhs += x@(label-point.offset)
        self.count += 1


def descent(watch,point,history):
    p,v = _arc(np.array(watch.ball),point.issued)
    pose = history[-1][1]
    lead = point.contact-point.issued
    offset = p[:2]+lead*v[:2]-pose[:2]
    dt = history[-1][0]-history[-2][0]
    velocity = (pose-history[-2][1])/dt
    feedback = (pose[3:5]/.025,velocity[:2]/.10,velocity[3:5]/.3)
    def action(i):
        _,measured,anchor,target = history[i]
        return ((target-anchor)[3:5]/.01,(target-measured)[3:5]/.02,
                (target-measured)[:2]/.004)
    return Descent(point.issued,point.contact,offset,v[:2],feedback,action(-1),action(-6))


class Crossing:
    """Accept one stereo descent after a visible rise, without requiring a hit."""
    def __init__(self,point,*,legacy=False):
        self.point = point
        self.legacy = legacy
        self.expired = False
        self.falling = False
        self.above = False
        self.last = None

    def capture(self,stamp,relative):
        old,self.last = self.last,None
        if self.expired or not .06<stamp-self.point.contact<.65:
            return None
        if relative is None or (old is not None and not 0<stamp-old[0]<=.08):
            if not self.legacy:
                self.expired = True
                return None
        if relative is None:
            return None
        if np.shape(relative)!=(3,) or not np.isfinite(relative).all():
            raise ValueError("Expected measured ball offset")
        self.last = stamp,relative
        self.above |= relative[2]>.095
        if old is None or not 0<stamp-old[0]<=.08:
            return None
        t,p = old
        if not self.legacy:
            if self.falling and relative[2]-p[2]>.012:
                self.expired = True
                return None
            self.falling |= p[2]-relative[2]>.012
            if p[2]>.076>=relative[2]:
                self.expired = True
        if self.above and p[2]>.076>=relative[2] and p[2]-relative[2]>.25*(stamp-t):
            a = (p[2]-.076)/(p[2]-relative[2])
            when = t+a*(stamp-t)
            if when-self.point.contact>.14:
                self.above = False
                return when,p[:2]+a*(relative-p)[:2]
        return None


def follow(data,arm,models,*,frozen=(),legacy=False):
    """Record forecasts and update as following frames become available."""
    watch = Watch(arm,window=.046)
    history = deque(maxlen=7)
    frames = {}
    for image in data["samples"]:
        frames.setdefault(image["sampled"],[]).append(image)
    results = []
    pending = deque()
    previous = None
    for row in data["exchanges"]:
        t = row["sampled"]
        if previous is not None and (not .016<=t-previous["sampled"]<=.055 or
                previous["ack"]>t or previous["late"] or
                not np.allclose(row["ref"][:5],previous["issued"][:5],atol=1.e-8,rtol=0.)):
            history.clear()
            pending.clear()
        previous = row
        pose,anchor,target = arm.pose(np.array([row[k][:5] for k in ("q","ref","issued")]))
        history.append((t,pose,anchor,target))
        for image in frames.get(t,()):
            watch.capture(image)
            stamp = image["stamp"]
            # A descending crossing can still be in the camera pipeline
            # when the next approach is already predicted.
            while pending and (pending[0][0].expired or stamp-pending[0][0].point.contact>=.65 or
                    (len(pending)>1 and stamp>pending[1][0].point.contact+.04)):
                pending.popleft()
            if not pending:
                continue
            relative = None
            if image["stereo"] and image["point"] is not None:
                # Interpolate the measured center at image exposure.
                h = list(history)
                for left,right in zip(h,h[1:]):
                    if left[0]<=stamp<=right[0]:
                        a = (stamp-left[0])/(right[0]-left[0])
                        relative = np.asarray(image["point"])-((1-a)*left[1][:3]+a*right[1][:3])
                        break
            crossing,result = pending[0]
            observed = crossing.capture(stamp,relative)
            if observed is not None:
                for name,fit in models.items():
                    if name not in frozen:
                        fit.learn(crossing.point,observed[1])
                result["label"] = observed
                result["learned_at"] = t
                pending.popleft()
        approach = watch.exchange(row)
        if row["late"]:
            pending.clear()
        if approach is None or data["active"] is None or t<data["active"]:
            continue
        point = descent(watch,approach,history)
        predictions = {name:fit.predict(point) for name,fit in models.items()}
        predictions["location"] = point.offset.copy()
        results.append(dict(point=point,predictions=predictions,label=None))
        pending.append((Crossing(point,legacy=legacy),results[-1]))
    return results
