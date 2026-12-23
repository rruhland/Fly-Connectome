"""Match non-orange balls across desk cameras using the ordinary pre-drop hold."""
import cv2
import numpy as np

from .bounce_scene import normalize


def spots(image):
    """Half-resolution candidates with measured hue, width and aspect ratio.

    Coordinates refer to sensor pixels. Width estimates size through vertical
    motion blur. Negative hue denotes an approximately neutral bright object.
    """
    hsv = cv2.cvtColor(cv2.resize(image,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2HSV)
    height,width = hsv.shape[:2]
    peak = int(hsv[::5,::5,2].max())
    floor = max(62,round(.78*peak))
    masks = (cv2.inRange(hsv,(0,0,floor),(179,70,255)),
             cv2.inRange(hsv,(34,113,48),(94,255,255)),
             cv2.inRange(hsv,(95,113,max(48,round(.54*peak))),(122,255,255)),
             cv2.inRange(hsv,(123,113,48),(166,255,255)))
    out = []
    for layer,mask in enumerate(masks):
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]:
            a,b,w,h = cv2.boundingRect(c)
            if not (12<=w<=55 and .72*w<h<3.7*w and min(a,b,width-a-w,height-b-h)>0):
                continue
            area = cv2.contourArea(c)
            if area<.54*w*h:
                continue
            (x,y),(small,big),theta = cv2.fitEllipse(c)
            if not (.76<4*area/(np.pi*max(1.,small*big))<1.11 and
                    .68*w<small<1.2*w and big<4.*small and
                    (big<1.4*small or min(theta,180-theta)<25.)):
                continue
            u,v = round(x),round(y)
            core = hsv[v-2:v+3,u-2:u+3]
            if core.shape!=(5,5,3) or not (a<u<a+w and b<v<b+h):
                continue
            hue,sat,value = map(int,np.median(core,axis=(0,1)))
            if layer==0:
                if sat>70 or value<floor:
                    continue
                hue = -1
            elif not (34<=hue<=166 and sat>=105):
                continue
            out.append((2*x+.5,2*y+.5,small,hue,big/small))
    return out


def aligned(candidates,transform):
    if transform is None:
        return []
    return [(*normalize(transform,c[:3],None,None)[0],*c[3:]) for c in candidates]


def same(a,b):
    return a==b if min(a,b)<0 else abs(a-b)<=13


def label(pair):
    hue = pair[0][3]
    if hue<0:
        return "White"
    if hue<80:
        return "Green"
    if hue<100:
        return "Cyan"
    if hue<124:
        return "Blue"
    return "Violet" if hue<150 else "Pink"


def match(options,anchor):
    """Reject ambiguous marks rather than switching to another circle."""
    x,_,r,hue,_ = anchor
    found = [c for c in options if same(c[3],hue) and .62*r<c[2]<1.45*r and abs(c[0]-x)<3.6*r]
    if len(found)==1:
        u,v,_,_,aspect = found[0]
        return (u,v,r) if aspect>1.3 else found[0][:3]
    return None


class Palette:
    """One local pair of appearances per attempt. No stored color identity."""
    def __init__(self):
        self.pair = None
        self.seen = None

    def select(self,t,track,table,wrist,orange):
        x,y,r = track.blade
        if self.pair is not None and not track.released and t-self.seen>.36:
            self.pair = None
        if self.pair is None:
            if track.rest is not None or track.anchor is not None or track.released:
                return orange
            a = orange[0]
            if a is not None and abs(a[0]-x)<.78*r and y-a[1]>5.5*a[2] and .16*r<a[2]<.40*r:
                return orange
            pairs = [(a,b) for a in table if abs(a[0]-x)<.64*r and .17*r<a[2]<.36*r
                     and y-a[1]>5.5*a[2] and a[4]<1.30
                     for b in wrist if same(a[3],b[3]) and b[4]<1.33 and 12.<b[2]<51.]
            if len(pairs)!=1:
                return orange
            self.pair = pairs[0]
            self.seen = t
        a,b = match(table,self.pair[0]),match(wrist,self.pair[1])
        if a is not None and b is not None:
            self.seen = t
        if not track.released:
            if track.rest is None and b is None:
                return None,None
            if track.rest is not None and a is not None:
                _,_,v,rad,_,(u,w,size) = track.rest
                # Require the other view to witness the downward move too.
                if a[1]-v>.28*rad and (b is None or b[1]-w<.18*size or abs(b[0]-u)>.95*size):
                    a = None
        return a,b
