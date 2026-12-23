"""CL717. Infer support motion at a held ball from the two available views."""
from collections import deque
import numpy as np
from . import flexible_desk as desk


class Flank:
    """Learn an edge from the local color change just outside the held ball."""
    def __init__(self, image, x, y, radius, side):
        self.r = radius
        self.x = x + side*1.28*radius
        self.y = y
        start = round(y-1.3*radius)
        stop = round(y+1.25*radius)
        self.valid = False
        if start < 0 or stop > image.shape[0]:
            return
        line = self.strip(image, start, stop)
        if line is None:
            return
        span = round(.72*radius)
        self.above = np.median(line[:span], axis=0)
        self.below = np.median(line[-span:], axis=0)
        self.contrast = np.linalg.norm(self.above-self.below)
        self.valid = self.contrast >= 20
        self.origin = self.locate(image, .9)
        self.valid &= self.origin is not None

    def strip(self, image, a, b):
        left, right = round(self.x-.12*self.r), round(self.x+.12*self.r)
        if left < 0 or right > image.shape[1] or right-left<2:
            return None
        return image[a:b, left:right].mean(axis=1)

    def locate(self, image, down):
        if not self.valid:
            return None
        lo = max(0, round(self.y-3*self.r))
        hi = min(image.shape[0], round(self.y+(min(6., down)+1.6)*self.r))
        line = self.strip(image, lo, hi)
        n = round(.60*self.r)
        if line is None or len(line)<2*n:
            return None
        def cost(ref):
            rgb = np.linalg.norm(line-ref, axis=1)/self.contrast
            return np.convolve(np.minimum(rgb, 1.5), np.ones(n)/n, 'valid')
        loss = cost(self.above)[:-n] + cost(self.below)[n:]
        best = int(np.argmin(loss))
        return lo+best+n if loss[best]<.88 else None


class Clearance:
    """No clock of expected release. Missing evidence always keeps the gate shut."""
    def __init__(self):
        self.recent = deque(maxlen=5)
        self.lock = self.previous = None
        self.tips = ()
        self.allowed = False
        self.veto_only = False

    def observe(self, row, wrist, now):
        from .desk_marks import cv2
        t = row['stamp']
        if now < t or (wrist and now < wrist['stamp']):
            raise ValueError('Unavailable image')
        ball, face, image = row['ball'], row['face'], row['image']
        arm = (wrist['ball'] if wrist and abs(wrist['stamp']-t)<=.052
               and now-wrist['stamp']<=.068 else None)
        before = self.previous
        self.previous = (t, ball) if ball else None
        note = dict(stamp=t, read=now, evidence=False, shifts=None, departure=None,
                    allowed=self.allowed, veto_only=self.veto_only)
        if self.allowed:
            return note
        if ball and face and arm and abs(ball[0]-face[0]) < .75*face[2]:
            self.recent.append([t,*ball,arm[1]])
        else:
            self.recent.clear()
        if len(self.recent)==5:
            points = np.asarray(self.recent)
            _, x, y, r, h = np.median(points, axis=0)
            if (t-points[0,0] <= .200 and max(np.ptp(points[:, 1:3], axis=0))<.18*r and
                    np.ptp(points[:,4]) < .35*r and r>=10.):
                self.lock = (x, y, r, h)
                self.tips = [Flank(image, x, y, r, side) for side in (-1,1)]
        if self.lock is None or not arm or not ball or not before or not .012<t-before[0]<=.085:
            return note
        x,y,r,h = self.lock
        down = (ball[1]-y)/r
        speed = .020*(ball[1]-before[1][1])/(r*(t-before[0]))
        note['departure'] = float(down)
        if not (.6<down<7. and .28<speed<3.5 and arm[1]>h+5 and
                abs(ball[0]-x)<1.15*r and .5*r<ball[2]<1.85*r):
            return note
        note['evidence'] = True
        shifts = []
        for tip in self.tips:
            z = tip.locate(image, down)
            shifts.append(None if z is None else float((z-tip.origin)/r))
        note['shifts'] = shifts
        attached = any(s is not None and s>.4*down for s in shifts)
        self.veto_only |= not attached
        note['veto_only'] = self.veto_only
        if attached or any(s is None for s in shifts):
            return note
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (6, 115, 64), (32, 255, 255))
        # Confirm the original patch has cleared. Locate the actual upper edge
        # of the departing streak, independent of its distorted radius.
        xa,xb = round(x-.65*r),round(x+.65*r)
        if np.mean(mask[round(y-.5*r):round(y+.45*r), xa:xb]>0)>.08:
            return note
        band = mask[:, round(ball[0]-.6*r):round(ball[0]+.6*r)]
        orange = np.flatnonzero((band>0).sum(axis=1)>.3*r)
        above = orange[(orange >= y-.9*r) & (orange <= ball[1])]
        if not len(above):
            return note
        clearance = min((above[0]-tip.origin)/r-shift for tip, shift in zip(self.tips,shifts,strict=True))
        note['clearance'] = float(clearance)
        if clearance > .1:
            self.allowed = note['allowed'] = True
        return note


class Images:
    """Simulated acquisition. The fitted layer modifies radius only outside the actor."""
    def __init__(self, rig, sensor, seed, model):
        self.streams = [desk.optics.Stream(rig, sensor, bool(k), seed+k) for k in range(2)]
        self.draws = [np.random.default_rng(seed+k) for k in (21, 22)]
        self.times = [-.475+r.uniform(0., .032) for r in self.draws]
        self.wrist = self.reference = None
        self.history, self.model = desk.residual.History(), model
        self.sizes = []

    def read(self, now, sample, overlay=None):
        from . import desk_marks as detector
        for k, cost in ((1,.001), (0,.009)):
            while self.times[k]+cost<=now:
                stream, t = self.streams[k], self.times[k]
                self.times[k] += (.048 if self.draws[k].random()<.088 else .032)
                image = stream.image(t, sample)
                stream.index += 1
                if overlay:
                    overlay(k, t, image)
                ball = stream.track.locate(t, image)
                if k:
                    self.wrist = dict(ball=ball, stamp=t)
                    continue
                if ball is None:
                    ball = detector.small_recovery(stream.track,t,image)
                center, shape = detector.black_face(image)
                face = None if center is None else [*center,float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))]
                if self.reference is None:
                    if ball and face:
                        self.sizes.append(ball[2])
                        if len(self.sizes)>=5:
                            self.reference = float(np.median(self.sizes))
                    else:
                        self.sizes.clear()
                else:
                    ratio = ball[2]/self.reference if ball else None
                    gap = (face[1]-ball[1])/self.reference if face and ball else None
                    features = self.history.observe(t,gap,ratio)
                    if ball:
                        size,_ = self.model.predict('local',features,ratio,bool(self.wrist and self.wrist['ball']))
                        ball = (*ball[:2], size*self.reference)
                yield dict(ball=ball, face=face, stamp=t, image=image), self.wrist
