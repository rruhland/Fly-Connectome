"""Color-independent circle proposals and online appearance tracking in BGR frames."""
import cv2
import numpy as np

ANGLES = np.arange(32)*np.pi/16
RAYS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=-1)


def masks(hsv, color=None, *, neutral=False):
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
    if neutral:
        # The underside of a neutral ball can be much darker than the lit rim.
        yield cv2.inRange(hsv, (0,0,64), (180,27,255))
        yield cv2.inRange(hsv, (0,0,64), (180,6,255))
    for low in (3, 6):
        yield cv2.inRange(hsv, (low,120,96 if low == 3 else 88), (24,255,255))
    # Overlaps allow a shaded sphere to straddle a boundary. The extra split
    # near red isolates a warm ball from a red rubber face.
    for low, high in ((3,24), (0,14), (14,42), (34,68), (58,100),
                      (87,123), (113,149), (140,175), (166,180)):
        yield cv2.inRange(hsv, (low,105,73), (high,255,255))


def oblique(contour, area, width, height):
    """Approximate area-equivalent radius for a sphere away from the optical axis."""
    if len(contour) < 8:
        return None
    (x, y), (small, large), angle = cv2.fitEllipse(contour)
    if not (0 < small < large and .43 < small/large < .85):
        return None
    fill = 4*area/(np.pi*small*large)
    if not .91 < fill < 1.05:
        return None
    # A projected sphere elongates along the radial direction. Reject
    # unrelated tilted contours and objects cut by the image boundaries.
    delta = np.array([x-width/2, y-height/2])
    a = np.deg2rad(angle)
    axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    if (np.linalg.norm(delta) < .18*min(width,height)
            or abs(axes[0] @ delta) > .35*np.linalg.norm(delta)):
        return None
    left, top, w, h = cv2.boundingRect(contour)
    if min(left, top, width-left-w, height-top-h) <= 0:
        return None
    return x, y, np.sqrt(small*large)/2, axes.T @ np.diag([small/2, large/2]) @ axes


def bright_masks(hsv):
    # Distinguish a lit core from dim surroundings of similar hue. Include
    # overlapping bands so a contiguous red blade need not absorb orange.
    for lo, hi in ((3,26), (0,179)):
        yield cv2.inRange(hsv, (lo,175,115), (hi,255,255))


def dim_masks(hsv):
    level = round(float(np.percentile(hsv[::8,::8,2],90)))
    if level < 105:
        floor = max(18,round(.28*level))
        for value in dict.fromkeys((max(40,level),max(40,round(.78*level)),floor)):
            yield cv2.inRange(hsv,(0,135,value),(179,255,255))
        yield cv2.inRange(hsv,(0,0,floor),(179,6,255))


def candidates(frame, previous=None, color=None, *, ellipses=False, bright=False, dim=False):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    layers = dim_masks(hsv) if dim else bright_masks(hsv) if bright else masks(hsv,color,neutral=ellipses)
    for mask in layers:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(contour)
            if not 130 < area < 28000:
                continue
            (x,y), r = cv2.minEnclosingCircle(contour)
            if not 7 < r < 95:
                continue
            fill = area/(np.pi*r*r)
            shape = None
            if ellipses and fill < .7:
                fit = oblique(contour, area, width, height)
                if fit is not None:
                    x,y,r,shape = fit
                    fill = .83
            if shape is None and min(x,y,width-x,height-y) < r:
                continue
            if dim and r < .021*min(width,height):
                continue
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
            rim = RAYS*r if shape is None else RAYS@shape
            rays = np.rint([x,y]+rim[None]*np.array([.42,.75,1.17])[:,None,None]).astype(int)
            vals = frame[rays[:,:,1].clip(0,height-1), rays[:,:,0].clip(0,width-1)].astype(float)
            diff = np.max(abs(vals[1]-vals[2]), axis=1)
            coverage = np.minimum(diff/60,1).mean()
            inner = np.median(vals[0],axis=0)
            if ellipses and r < .021*min(width,height) and (shape is not None or np.ptp(inner)<28):
                continue
            if ellipses and r > .095*min(width,height) and inner[2] > 3*max(inner[:2]):
                # Large saturated red disks are ambiguous with the paddle.
                continue
            variation = np.mean(np.abs(vals[0]-inner))
            score = fill+circle+.65*coverage-.003*variation
            if score >= (1.63 if near else 1.75):
                yield score, np.array([x,y,r]), inner


class Appearance:
    def __init__(self, *, ellipses=False, rescue=False, dim=False):
        self.ellipses = ellipses
        self.rescue = rescue
        self.dim = dim
        self.color = self.last = None
        self.misses = 0

    def best(self, frame, bright, *, dim=False):
        best = None
        for score, circle, color in candidates(frame,self.last,self.color,
                                                ellipses=self.ellipses,bright=bright,dim=dim):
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
        return best

    def locate(self, frame):
        best = self.best(frame,False)
        if self.rescue and (best is None or best[1][2] < .021*min(frame.shape[:2])):
            alternate = self.best(frame,True)
            if alternate is not None and (best is None or alternate[0] > best[0]):
                best = alternate
        if self.dim and (best is None or best[1][2] < .021*min(frame.shape[:2])):
            alternate = self.best(frame,False,dim=True)
            if alternate is not None and (best is None or alternate[0] > best[0]):
                best = alternate
        if best is None:
            self.misses += 1
            if self.misses >= 3:
                self.color = self.last = None
            return None
        _, self.last, color = best
        self.misses = 0
        self.color = color if self.color is None else .65*self.color + .35*color
        return tuple(float(k) for k in self.last.round(1))
