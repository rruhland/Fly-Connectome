"""CL432. Learn a small equivariant map from a ball outcome to direct rates."""
from copy import deepcopy
import numpy as np
from .visible_returns import Flight


def fit(data, shuffle=False):
    """Coefficients for effect features parallel and perpendicular to a tool axis.

    Reflect each observation in two moving frames, and measure each orientation
    against nearby reference frames. Only table actions supply training labels.
    """
    keep = (data['a']<=2)&np.isfinite(data['target'][:,1]).all(1)
    n,v,w,u = [x[keep] for x in (data['n'],data['incoming'],data['target'][:,1],data['velocity'])]
    if shuffle:
        w = np.random.default_rng(432).permutation(w)
    dot = lambda x,y: (x*y).sum(1)
    # Frame changes add the same velocity to all three observations.
    aug = lambda x: (dot(x,n)[:,None]+np.array([-2.,2.])).ravel()
    parallel = np.linalg.lstsq(np.column_stack([aug(v),aug(w)]),aug(u),rcond=None)[0]
    # Rotate a reference axis away from the measured blade, symmetrically.
    p = np.cross(n,[0.,0.,1.])
    p /= np.linalg.norm(p,axis=1,keepdims=True)
    sides = np.stack((p,-p,np.cross(n,p),-np.cross(n,p)))
    r = (n+.12*sides)/np.hypot(1,.12)
    def lateral(x):
        return (x-r*(r*x).sum(-1,keepdims=True)).reshape(-1)
    length = np.linalg.norm(w-v,axis=1,keepdims=True)
    across = np.linalg.lstsq(np.column_stack([lateral(v/length),lateral(w/length)]),
                             lateral(n),rcond=None)[0]
    return np.stack([parallel,across])


class Player:
    def __init__(self,arm,limits,model,effect,rise,learn=False):
        self.arm,self.effect,self.rise = arm,effect,rise
        self.model,self.learn = deepcopy(model),learn
        self.stride,self.lo,self.hi = limits[:,:5]
        np.testing.assert_allclose(self.stride,model.stride)
        self.limit = np.minimum(.8,np.deg2rad(55)/(60*self.stride))
        self.flight = Flight()
        self.tick = 0
        self.deadline = None

    def begin(self,q):
        self.ref = self.rest = q.copy()
        pose = self.arm.pose(q)[0]
        self.center,self.axis = pose[:3],pose[3:]
        jac = self.arm.tangent(q)
        # Project the two ball channels onto each joint's measured sensitivities.
        s = self.axis@jac[:3]
        self.axial = s/(s@s+1.e-6)
        self.cross = jac[3:].T/(np.square(jac[3:]).sum(0)[:,None]+.05)
        self.cross /= np.maximum(1.,np.linalg.norm(jac[3:]@self.cross,axis=0))

    def read(self,q):
        left = self.deadline-self.tick
        t = np.clip(left,2.,len(self.model.gram))
        j = int(t)-1
        def weights(k):
            return np.linalg.solve(self.model.gram[k],self.model.target[k])
        c = weights(j)
        if t>j+1:
            c += (t-j-1)*(weights(j+1)-c)
        ref,tracking,v = self.model.state
        baseline = c[0]*(self.rest-ref)/(self.stride*t)+c[2]*tracking+c[3]*v
        # Compose the learned body and table effects before applying the cue.
        pool = self.cue@self.axis
        tangent = self.cue-np.outer(pool,self.axis)
        drive = np.outer(self.axial,self.effect[0])@(pool/60)
        steer = ((self.cross@tangent.T)@self.effect[1])/self.scale
        return baseline+((c[1]+c[0]*(t-left)/t)*drive+c[0]*steer/t)/self.stride

    def step(self,x,q):
        if not self.tick:
            self.begin(q)
        self.model.observe(q,self.ref,self.learn)
        observed = self.flight.update(self.tick,x,self.center[2]+.026)
        if observed is not None:
            self.deadline,at,incoming = observed
            # Ball-space request only. Center it on its next descent.
            vertical = np.sqrt(19.62*self.rise)
            request = np.r_[(self.center[:2]-at)*(4.905/vertical),vertical]
            self.cue = np.stack([incoming,request])
            self.scale = max(.25,np.linalg.norm(request-incoming))
        active = self.deadline is not None and self.tick<self.deadline+2
        u = np.clip(self.read(q),-self.limit,self.limit) if active else np.zeros(5)
        self.model.record(u)
        self.ref = np.clip(self.ref+self.stride*u,self.lo,self.hi)
        self.tick += 1
        return u
