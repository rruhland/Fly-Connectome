"""Color-independent circle proposals and online appearance tracking in BGR frames."""
import cv2
import numpy as np

ANGLES = np.arange(32)*np.pi/16
RAYS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=-1)


def masks(hsv, color=None):
    """Overlapping hue bands, plus a bright neutral channel."""
    if color is not None:
        h,s,v = map(int,cv2.cvtColor(np.uint8([[color]]),cv2.COLOR_BGR2HSV)[0,0])
        if s>90:
            # Re-segment using the tracked core, including a hue wrap at red.
            floor = round(s*.72)
            def band(lo,hi):
                return cv2.inRange(hsv,(lo,floor,v//3),(hi,255,255))
            lo,hi = h-9,h+9
            mask = band(max(0,lo),min(179,hi))
            if lo<0:
                mask |= band(lo+180,179)
            if hi>179:
                mask |= band(0,hi-180)
            yield cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    yield cv2.inRange(hsv, (0,0,158), (180,78,255))
    for low in (3, 6):
        yield cv2.inRange(hsv, (low,120,96 if low == 3 else 88), (24,255,255))
    # Overlaps allow a shaded sphere to straddle a boundary. The extra split
    # near red isolates a warm ball from a red rubber face.
    for low, high in ((3,24), (0,14), (14,42), (34,68), (58,100),
                      (87,123), (113,149), (140,175), (166,180)):
        yield cv2.inRange(hsv, (low,105,73), (high,255,255))


def candidates(frame, previous=None, color=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    for mask in masks(hsv,color):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(contour)
            if not 130 < area < 28000:
                continue
            (x,y), r = cv2.minEnclosingCircle(contour)
            if not 7 < r < 95 or min(x,y,width-x,height-y) < r:
                continue
            fill = area/(np.pi*r*r)
            # A touching paddle can erase the lower rim of a moving ball.
            # Relax shape only for a nearby, similarly sized prior detection.
            near = (previous is not None and .78 < r/previous[2] < 1.28
                    and np.hypot(x-previous[0],y-previous[1]) < 2*r)
            if fill < (.55 if near else .65):
                continue
            perimeter = cv2.arcLength(contour,True)
            circle = 4*np.pi*area/(perimeter*perimeter)
            if circle < .56:
                continue
            # Score the boundary all the way around, not just its brightest side.
            rays = np.rint([x,y]+RAYS[None]*r*np.array([.42,.75,1.17])[:,None,None]).astype(int)
            vals = frame[rays[:,:,1].clip(0,height-1), rays[:,:,0].clip(0,width-1)].astype(float)
            diff = np.max(abs(vals[1]-vals[2]), axis=1)
            coverage = np.minimum(diff/60,1).mean()
            inner = np.median(vals[0],axis=0)
            variation = np.mean(np.abs(vals[0]-inner))
            score = fill+circle+.65*coverage-.003*variation
            if score >= (1.63 if near else 1.75):
                yield score, np.array([x,y,r]), inner


class Appearance:
    def __init__(self):
        self.color = self.last = None
        self.misses = 0

    def locate(self, frame):
        best = None
        for score, circle, color in candidates(frame,self.last,self.color):
            if self.last is not None:
                d = np.linalg.norm(circle[:2]-self.last[:2])
                ratio = abs(np.log(circle[2]/self.last[2]))
                match = np.max(abs(self.color-color))
                if score < 1.75 and match > 50:
                    continue
                if self.misses < 2 and (d > 8*self.last[2]+30 or ratio > .6):
                    continue
                score += .45*np.exp(-match/60) + .24*np.exp(-d/(3*self.last[2])) - .3*ratio
            if best is None or score > best[0]:
                best = score,circle,color
        if best is None:
            self.misses += 1
            if self.misses >= 3:
                self.color = self.last = None
            return None
        _, self.last, color = best
        self.misses = 0
        self.color = color if self.color is None else .65*self.color + .35*color
        return tuple(float(k) for k in self.last.round(1))
