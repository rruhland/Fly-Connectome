"""CL442. Direct response to one sensed velocity in a reciprocal frame."""
import numpy as np
from . import ball_effect as body


def fit(data):
    mask = (data['a']<=2)&np.isfinite(data['target'][:,1]).all(1)
    n,v,w,u = [a[mask] for a in (data['n'],data['incoming'],data['target'][:,1],data['velocity'])]
    frame = (v+w)/2
    x = v-frame
    axial = (x*n).sum(1)
    surface = ((u-frame)*n).sum(1)
    drive = (axial@surface)/(axial@axial)
    p = np.cross(n,[0.,0.,1.])
    p /= np.linalg.norm(p,axis=1,keepdims=True)
    sides = np.stack((p,-p,np.cross(n,p),-np.cross(n,p)))
    r = (n+.12*sides)/np.hypot(1,.12)
    def across(y):
        return (y-r*(r*y).sum(-1,keepdims=True)).ravel()
    cue = across(x/np.linalg.norm(x,axis=1,keepdims=True))
    steer = (cue@across(n))/(cue@cue)
    return np.array([[drive],[steer]])


class Player(body.Player):
    """Reuse the CL432 motor channels, with no outgoing vector or height input."""
    def __init__(self,arm,limits,model,effect,learn):
        super().__init__(arm,limits,model,effect,None,learn)

    def update(self,observed):
        self.deadline,_,incoming = observed
        self.cue = incoming[None,:]
        self.scale = max(.25,np.linalg.norm(incoming))

    def step(self,x,q):
        if not self.tick:
            self.begin(q)
        self.model.observe(q,self.ref,self.learn)
        observed = self.flight.update(self.tick,x,self.center[2]+.026)
        if observed is not None:
            self.update(observed)
        active = self.deadline is not None and self.tick<self.deadline+2
        u = np.clip(self.read(q),-self.limit,self.limit) if active else np.zeros(5)
        self.model.record(u)
        self.ref = np.clip(self.ref+self.stride*u,self.lo,self.hi)
        self.tick += 1
        return u
