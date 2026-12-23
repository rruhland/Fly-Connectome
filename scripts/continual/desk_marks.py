"""Offline, camera-free copy of the real R8 pure image operators at aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91."""
import cv2
import numpy as np


# scripts/continual/bounce_desk.py

_LEVELS = np.arange(256,dtype=np.int16)

_GREEN = np.clip(1.7*_LEVELS+4,33,255).astype(np.uint8)

_BLUE = np.clip(1.45*_LEVELS+4,33,255).astype(np.uint8)

def red_mask(smooth):
    """Exact red-blade thresholds without full-frame floating point arrays."""
    if smooth.dtype!=np.uint8:
        b,g,r = cv2.split(smooth.astype(np.int16))
        return ((r>33)&(r>1.7*g+4)&(r>1.45*b+4)).astype(np.uint8)
    b,g,r = cv2.split(smooth)
    threshold = cv2.max(cv2.LUT(g,_GREEN),cv2.LUT(b,_BLUE))
    return cv2.compare(r,threshold,cv2.CMP_GT) >> 7

def blade_candidates(mask):
    """Yield eligible whole contours in descending area order."""
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    for c in sorted(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],
                    key=cv2.contourArea,reverse=True):
        area = cv2.contourArea(c)
        if area<750:
            break
        x,y,w,h = cv2.boundingRect(c)
        if min(x,y,mask.shape[1]-x-w,mask.shape[0]-y-h)<2 or w<88 or h>w*.85:
            continue
        center,(a,b),theta = cv2.fitEllipse(c)
        if not (90<b<355 and .10<a/b<.84 and .58<4*area/(np.pi*a*b)<1.22):
            continue
        if not x< center[0]<x+w or not y<center[1]<y+h:
            continue
        t = np.deg2rad(theta)
        axes = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        yield np.array(center),axes@np.diag([(a/2)**2,(b/2)**2])@axes.T

# scripts/continual/bounce_rim.py

ANGLES = np.arange(64) * (np.pi/32)

UNIT = np.stack((np.cos(ANGLES), np.sin(ANGLES)))

def support(mask, center, shape):
    """Fraction of directions with red just inside and background outside."""
    values, vectors = np.linalg.eigh(shape)
    if values[0] < 1:
        return 0
    rim = (vectors * np.sqrt(values)) @ UNIT
    x, y = np.rint(center[:, None] + np.hstack((.85*rim, 1.15*rim))).astype(int)
    valid = (x>=0) & (x<mask.shape[1]) & (y>=0) & (y<mask.shape[0])
    inside, outside = np.split(mask[y.clip(0,mask.shape[0]-1),x.clip(0,mask.shape[1]-1)], 2)
    return int(np.count_nonzero(valid[:64] & valid[64:] & (inside>0) & (outside==0)))

# scripts/continual/bounce_edge_grip.py

def black_face(image):
    smooth = cv2.GaussianBlur(image,(5,5),0)
    red = red_mask(smooth)
    gray = cv2.cvtColor(smooth,cv2.COLOR_BGR2GRAY)
    # Look for a whole dark ellipse with a red strip just below it.
    # A monitor bezel or an unmarked dark patch is insufficient.
    best = 0
    result = None,None
    for level in (51,72,36):
        mask = cv2.compare(gray,level,cv2.CMP_LT)
        mask[red>0] = 0
        for center,shape in blade_candidates(mask):
            x,y = center
            rx,ry = np.sqrt(np.diag(shape))
            if ry>.68*rx or rx<46:
                continue
            # Sample below the lower half of the fitted ellipse, including
            # the slope of a slightly tilted paddle.
            dx = np.linspace(-.83,.83,25)
            dy = shape[0,1]/rx*dx+np.sqrt(np.linalg.det(shape)*(1-dx**2))/rx
            u = np.rint(x+rx*dx).astype(int)
            v = np.rint(y+dy+np.arange(-3,15)[:,None]).astype(int)
            band = red[v.clip(0,len(red)-1),u.clip(0,red.shape[1]-1)]
            count = int((band.sum(axis=0)>=2).sum())
            if count<10:
                continue
            quality = support(mask,center,shape)
            if quality>=37 and count+quality>best:
                result,best = (center,shape),count+quality
        if best>=75:
            break
    return result

# scripts/continual/bounce_sighting_blur.py

def small_recovery(tracker,stamp,image):
    """An extra low-saturation search only for a missed, recently held small ball.

    Called after the usual detector returned None. Do not seed the next
    search with a recovered mark, and never override a real detection.
    """
    if tracker.seed is None:
        return None
    when,anchor = tracker.seed
    x,y,r = anchor
    if not (11.<=r<15. and 0.<stamp-when<.115):
        return None
    mark = tracker.recover(image,anchor)
    if mark is None:
        return None
    u,v,_ = mark
    if abs(u-x)<.85*r and .2*r<v-y<7.*r:
        return mark
    return None

# scripts/bouncing/ready_views.py

def orange_ball(image,*,floor=136):
    """Local 40 mm orange ball profile for a bright monitor behind a red blade."""
    mask = cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),(8,158,floor),(32,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    for contour in sorted(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],
                          key=cv2.contourArea,reverse=True):
        area = cv2.contourArea(contour)
        if area < 300:
            break
        if len(contour)<10:
            continue
        x,y,w,h = cv2.boundingRect(contour)
        if min(x,y,image.shape[1]-x-w,image.shape[0]-y-h)<=1:
            continue
        (u,v),(a,b),_ = cv2.fitEllipse(contour)
        if 19<a<=b<105 and a>.57*b and .77<4*area/(np.pi*a*b)<1.09:
            return (u,v,float(np.sqrt(a*b)/2))
    return None

class OrangeTrack:
    """Extend an acquired circle through a short vertical exposure streak."""
    def __init__(self):
        self.last = None

    def locate(self,stamp,image):
        ball = orange_ball(image)
        if ball is not None:
            self.last = stamp,ball
            return ball
        if self.last is None or not 0 < stamp-self.last[0] <= .16:
            return None
        x,y,r = self.last[1]
        # The screen mixes blue into the moving orange ball. Only relax
        # saturation near a recent circle, never to acquire a new object.
        hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,(6,85,85),(32,255,255))
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        options = []
        for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            u,v,w,h = cv2.boundingRect(contour)
            if not (1.1*r<w<2.7*r and 2.4*r<h<6.5*r and h>1.35*w):
                continue
            if min(u,v,image.shape[1]-u-w,image.shape[0]-v-h)<=1:
                continue
            dx,dy = u+w/2-x,v+h/2-y
            area = cv2.contourArea(contour)
            if (abs(dx)<1.4*r and .35*r<abs(dy)<8*r and
                    area>max(1.8*r*r,.28*w*h)):
                options.append((abs(dx)+.18*abs(dy),u+w/2,v+h/2))
        if options:
            _,u,v = min(options)
            # Blur changes the long axis, not the sphere's apparent size.
            return u,v,r
        return None

def partial_orange(image,*,dark=False):
    """Look for a surviving circular rim when the blade or fingers touch it."""
    low = (6,148,72) if dark else (7,148,150)
    mask = cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),low,(31,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    options = []
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if not (19<=min(w,h) and max(w,h)<95 and min(w,h)>.69*max(w,h)):
            continue
        if min(x,y,image.shape[1]-x-w,image.shape[0]-y-h)<=1:
            continue
        (u,v),r = cv2.minEnclosingCircle(c)
        fill = cv2.contourArea(c)/(np.pi*r*r)
        if fill<.44:
            continue
        rim = np.linalg.norm(c[:,0]-[u,v],axis=1)
        support = np.mean(rim>.85*r)
        if support>.41:
            options.append((fill+support,u,v,r))
    if options:
        _,u,v,r = max(options)
        return u,v,r
    return None

class LightTrack(OrangeTrack):
    """Recover dark spheres from chroma when the bright profile fails."""
    def locate(self,stamp,image):
        bright = super().locate(stamp,image)
        if bright is not None:
            return bright
        # Use the high end of the local luminance distribution to exclude
        # sensor noise. Keep a separate ceiling for a bright monitor.
        peak = np.percentile(image[::12,::12].max(axis=2),85)
        floor = round(float(np.clip(.58*peak,43,82)))
        smooth = cv2.GaussianBlur(image,(5,5),1.)
        dim = orange_ball(smooth,floor=floor)
        if dim is None:
            dim = partial_orange(smooth,dark=peak<115)
        if dim is not None and self.last is not None and 0<stamp-self.last[0]<.12:
            # A remote orange patch should not steal the dim track on a
            # single noisy frame. Do allow a large vertical fall.
            x,y,r = self.last[1]
            if abs(dim[0]-x)>3*r or abs(dim[1]-y)>10*r:
                return None
        if dim is not None:
            self.last = stamp,dim
            return dim
        return None

class Streak(LightTrack):
    """Short fallback seeded by a regular detection, never by its own output."""
    def __init__(self):
        super().__init__()
        self.seed = None

    @staticmethod
    def recover(image,prior):
        """Relax saturation locally where a moving ball mixes with the background."""
        x,y,r = prior
        rows,cols = image.shape[:2]
        x0,x1 = max(0,int(x-3.2*r)),min(cols,int(x+3.2*r))
        y0,y1 = max(0,int(y-8*r)),min(rows,int(y+10*r))
        if x0>=x1 or y0>=y1:
            return None
        hsv = cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,(7,80,48),(31,255,255))
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        choices = []
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            a,b,w,h = cv2.boundingRect(c)
            if (not 1.2*r<w<2.6*r or not 1.45*r<h<5.8*r
                    or min(a,b,x1-x0-a-w,y1-y0-b-h)<2):
                continue
            area = cv2.contourArea(c)
            if area<max(1.65*r*r,.53*w*h):
                continue
            m = cv2.moments(c)
            u,v = x0+m["m10"]/area,y0+m["m01"]/area
            if abs(u-x)<1.55*r and abs(v-y)<8*r:
                choices.append((abs(u-x)+.25*abs(v-y),u,v))
        if choices:
            _,u,v = min(choices)
            return u,v,r
        return None

    def locate(self,stamp,image):
        mark = super().locate(stamp,image)
        if self.seed is not None:
            t,prior = self.seed
            x,y,r = prior
            dt = stamp-t
            if r>=15 and 0<dt<.115:
                if (mark is None or not .69*r<mark[2]<1.52*r
                        or abs(mark[0]-x)>2*r or abs(mark[1]-y)>9*r):
                    found = self.recover(image,prior)
                    if found is not None:
                        self.last = stamp,found
                        return found
        if mark is not None:
            self.seed = stamp,mark
        return mark

class PersistentStreak(Streak):
    """Keep the last local search through a brief jump to distant clutter."""
    def locate(self,stamp,image):
        seed = self.seed
        mark = super().locate(stamp,image)
        if seed is not None and mark is not None:
            when,(x,y,r) = seed
            if (r>=15 and 0<stamp-when<.115 and mark[2]<.74*r
                    and (abs(mark[0]-x)>2*r or abs(mark[1]-y)>9*r)):
                self.last = self.seed = seed
                return None
        return mark
