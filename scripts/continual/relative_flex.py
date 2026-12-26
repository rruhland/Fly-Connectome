"""Estimate the paddle's response to a joint movement from paired side marks."""
import numpy as np
from scipy.optimize import nnls
from .blade_learning import TANGENT,GRID
from . import ready_lag


def clock(ticks,frames):
    """Lens velocity gives an exposure estimate for this completed movement."""
    pairs = [(t,now,b,u) for t,now,b,u in frames if b and u and b[2]>0]
    if len(pairs)<6:
        return [],None
    x = np.array([abs(u[0]-b[0])*76/b[2] for _,_,b,u in pairs])
    distance = np.median(x)
    keep = [f for d,f in zip(x,pairs,strict=True) if abs(d-distance)<18]
    data = dict(active=next((t for t,q,s in ticks if s),None),
                exchanges=[dict(sampled=t,q=np.radians([0,*q]).tolist()) for t,q,s in ticks],
                samples=[dict(stamp=t,sampled=now) for t,now,b,u in keep],
                marks=[[u,None,None] for t,now,b,u in keep])
    estimate = ready_lag.measure(data,TANGENT[1]+np.radians(distance))
    if not estimate or estimate['correlation']<.95:
        return keep,None
    return keep,estimate['ms']


def response(t,q,stamp):
    # Motion is integrated over the approximate duration of one exposure.
    time = stamp[:,None]+np.linspace(-.013,.013,5)
    delayed = np.maximum(time[:,:,None]-t[:-1],0.)
    dv = np.diff(np.diff(q@TANGENT[1])/np.diff(t),prepend=0.)
    return np.column_stack([-(np.exp(-d*delayed)*np.sin(w*delayed)@dv).mean(axis=1)/w
                            for w,d in GRID])


class Flex:
    def __init__(self,prior):
        self.prior = np.array(prior)
        self.xx = 25*np.eye(len(GRID))
        self.xy = self.xx@self.prior
        self.lessons = 0

    def model(self):
        root = np.linalg.cholesky(self.xx)
        gains = nnls(root.T,np.linalg.solve(root,self.xy))[0]
        gains /= max(1.,gains.sum())
        return [(w,d,float(v)) for (w,d),v in zip(GRID,gains,strict=True) if v>0.]

    def learn(self,ticks,marks,age,paired=True):
        if age is None or len(marks)<12 or len(ticks)<12:
            return False
        t = np.array([x[0] for x in ticks])
        q = np.array([x[1] for x in ticks])
        if np.any(np.diff(t)<=0) or np.any(np.diff(t)>.085) or not np.isfinite(q).all():
            return False
        frames = [f for f in marks if t[0]+.015<=f[0]-age*.001<=t[-1]-.015]
        if len(frames)<12 or np.ptp(q@TANGENT[1])<5:
            return False
        stamp = np.array([f[0] for f in frames])-age*.001
        b,u = (np.array([f[i] for f in frames]) for i in (2,3))
        scale = 76/np.median(b[:,2])
        if paired:
            # When the wrist turns down, the rigid lens rises relative to
            # the nominal blade. Add back that rotation in the side image.
            spacing = scale*np.median(abs(b[:,0]-u[:,0]))
            rotation = np.interp(stamp,t,np.radians(q.sum(axis=1)))
            rigid = -spacing*rotation
            observed = (u[:,1]-b[:,1])*scale
        else:
            rigid = np.interp(stamp,t,q@TANGENT[1])
            observed = -scale*b[:,1]
        x = response(t,q,stamp)
        # Unknown rest offset. Allow a small error in perspective and scale
        # separately per camera, without writing it into the vibration model.
        ref = np.column_stack([np.ones(len(x)),rigid-rigid.mean()])
        y = observed-rigid
        weight = np.ones(len(x))
        for _ in range(3):
            P = ref.T*weight
            projection = np.linalg.solve(P@ref+np.diag([0.,100.]),P)
            a = x-ref@(projection@x)
            b = y-ref@(projection@y)
            xx = self.xx+(x.T*weight)@a
            xy = self.xy+(x.T*weight)@b
            residual = b-a@np.linalg.solve(xx,xy)
            weight = np.minimum(1.,1./np.maximum(abs(residual),1.e-8))
        if np.median(abs(residual))>2.:
            return False
        self.xx,self.xy = xx,xy
        self.lessons += 1
        return True


def latent_age(ticks,frames,model):
    """Find the lag that agrees with what was already learned before this drop."""
    if len(frames)<12:
        return
    t = np.array([v[0] for v in ticks])
    z = np.array([v[1] for v in ticks])@TANGENT[1]
    f = [v for v in frames if t[0]+.10<=v[0]<=t[-1]]
    if len(f)<12 or np.ptp(z)<5:
        return
    times = np.arange(t[0],t[-1],.002)
    age = np.maximum(times[:,None]-t[:-1],0.)
    dv = np.diff(np.diff(z)/np.diff(t),prepend=0.)
    blade = np.interp(times,t,z)
    for w,d,gain in model:
        blade -= gain*(np.exp(-d*age)*np.sin(w*age))@dv/w
    ms = np.arange(20,81)
    stamp,_,b,_ = zip(*f)
    observed = -np.array(b)[:,1]*76/np.median(np.array(b)[:,2])
    pred = np.interp(np.array(stamp)-ms[:,None]*.001,times,blade)
    err = pred-observed
    loss = np.mean(np.minimum(9.,(err-np.median(err,axis=1,keepdims=True))**2),axis=1)
    return int(ms[np.argmin(loss)]) if loss.min()<4 else None
