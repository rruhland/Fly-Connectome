"""One measured lateral component for a side view of the black paddle.

Use the visible handle to orient the image, then the falling ball to discount
camera roll. No saved extrinsics, future frames or assumed incoming speed.
"""
import numpy as np

from .bounce_plumb import descent


def tip_side(gray,face,shape):
    """Return +1 for a rightward tip, -1 for left and zero for ambiguity.

    Look for a narrow shaft continuing from just one end of the ellipse.
    Both a top and a bottom edge must persist across most of the strip.
    Use raw frame coordinates here, before table registration.
    """
    if gray is None or face is None or shape is None or gray.ndim!=2:
        return 0
    x,y = face
    m = np.asarray(shape)
    if m.shape!=(2,2) or not np.isfinite(m).all() or not 45**2<m[0,0]<150**2:
        return 0
    width = np.sqrt(m[0,0])
    slope = m[1,0]/m[0,0]
    if abs(slope)>.40 or not np.isfinite([x,y]).all():
        return 0
    scores = []
    for sign in (-1,1):
        dx = sign*width*np.linspace(1.05,1.48,22)
        u = np.rint(x+dx).astype(int)
        v = np.rint(y+slope*dx+width*np.linspace(-.33,.33,35)[:,None]).astype(int)
        if u.min()<0 or v.min()<0 or u.max()>=gray.shape[1] or v.max()>=gray.shape[0]:
            return 0
        patch = gray[v,u].astype(float)
        # Reject a single background step, e.g. a monitor edge.
        diff = np.diff(patch,axis=0)
        contrast = np.minimum(-diff.min(axis=0),diff.max(axis=0))
        scores.append(float(np.median(contrast)))
    a,b = scores
    if max(a,b)<14. or max(a,b)<3.*min(a,b) or min(a,b)>12.:
        return 0
    return 1 if a>b else -1


def handle_direction(rows):
    """Require agreement across distinct views of the settled pose."""
    frames = {r["stamp"]:r for r in rows}
    votes = [tip_side(r.get("gray"),r.get("blade"),r.get("shape"))
             for r in list(frames.values())[-5:]]
    return int(np.sign(sum(votes))) if abs(sum(votes))>=3 and not (-1 in votes and 1 in votes) else 0


class Lateral:
    """Supply CL694 with measured error and rate along the observable pitch axis."""
    def __init__(self,tip,blade,tangent):
        if type(tip) is not int or tip not in (-1,0,1):
            raise ValueError("Invalid paddle direction")
        self.tip = tip
        self.blade = np.asarray(blade)
        normal = tangent[3:5,1]
        size = np.linalg.norm(normal)
        self.axis = normal/size if .8<size<1.1 and np.all(tangent[2,1:4]<0.) else None
        self.line = self.last = self.previous = None
        self.risen = False
        self.bias = self.delta = 0.
        self.events = []

    def observe(self,packet,now,active,samples,marks):
        """Only steer a return following a measured rise. Keep desk height unchanged."""
        self.delta = 0.
        if (not self.tip or self.axis is None or packet is None or len(samples)<2
                or len(marks)!=len(samples) or now-active<.085):
            return
        a,b = samples[-2:]
        t = b["stamp"]
        dt = t-a["stamp"]
        if (not .015<=dt<=.085 or not t<=b["sampled"]<=now or now-t>.065
                or a["point"] is None or b["point"] is None or a["sampled"]<active):
            return
        p,q = marks[-2][1],marks[-1][1]
        x,_,width = self.blade
        if (p is None or q is None or not 8.<p[2]<45 or not .65*p[2]<q[2]<1.5*p[2]
                or max(abs(p[0]-x),abs(q[0]-x))>.96*width):
            return
        # A blurred return can briefly hide the face. Use only a recent
        # registered center, never the ball itself as the face reference.
        face = next((m[0] for s,m in zip(reversed(samples[-4:]),reversed(marks[-4:]))
                     if m[0] is not None and t-s["stamp"]<=.115),None)
        if face is None or abs(face[0]-x)>.38*width or not .65*q[2]<face[1]-q[1]<5.*width:
            return
        if not self.risen:
            if p[1]-q[1]<.36*p[2] or face[1]-q[1]<1.7*q[2]:
                return
            self.risen = True
        if self.line is None:
            self.line = descent([(s["stamp"],m[1]) for s,m in zip(samples[-24:],marks[-24:])],active)
        if self.line is None or abs(self.line[0])>.35:
            return
        slope = self.line[0]
        scale = self.tip*.076/width
        offset = scale*(q[0]-face[0]+slope*(face[1]-q[1]))
        rate = scale*(q[0]-p[0]-slope*(q[1]-p[1]))/dt
        if abs(offset)>.065 or abs(rate)>.42 or not np.isfinite([offset,rate]).all():
            return
        if t!=self.last:
            # Limit pixel jitter. The first observation after a gap stands
            # alone. Never update a rate or an actuator trim twice per frame.
            if self.last is not None and t-self.last<.085:
                rate = .6*rate+.4*self.previous
            self.last,self.previous = t,rate
            # A bounded face-angle correction in the same direction as
            # CL638's transverse feedback. Split its *change* across pitch
            # axes before coordinated damping. No accumulating velocity.
            target = -np.clip(.11*rate+.52*offset,-.021,.021)
            if abs(rate)<.045 and abs(offset)<.008:
                target = 0.
            self.delta = float(np.clip(target-self.bias,-.0095,.0095))
            self.bias += self.delta
            self.events.append([now,t,round(float(offset*1000),2),round(float(rate*1000),2),
                                round(float(np.degrees(self.delta)),4)])
        packet[:2] += self.axis*offset
        packet[3:5] += self.axis*self.previous

    def trim(self,action,stride):
        if not self.delta:
            return action
        out = action.copy()
        out[1:4] += self.delta/(3.*stride[1:4])
        return out
