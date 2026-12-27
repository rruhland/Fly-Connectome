"""CL1915. Public displacement filter and offline static rate projection."""
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .depth_practice import target, STEP
from .phase_motor import features

RIGID = np.r_[1., np.zeros(11)]
SCALE = target(STEP*np.eye(3))[:,1]*30.  # mm/s per encoder count per read


class Face:
    def __init__(self):
        self.mass = 16.*np.eye(len(RIGID))
        self.drive = 16.*RIGID.copy()

    def response(self):
        return np.linalg.solve(self.mass, self.drive)

    def learn(self, views, readings, age):
        """Use completed observations only. No fresh optical evidence at test time."""
        ticks, q = zip(*readings,strict=True)
        z = target(q)[:,1]
        clean = [(v["gate"]["stamp"]-age,v["face"][1],v["face"][2]) for v in views
                 if v["gate"]["read"] <= ticks[-1] and v["face"] and 45 < v["face"][2] < 178]
        if len(clean)<5:
            return 0
        t, y, size = np.asarray(clean).T
        if np.any(np.diff(ticks)<=0) or np.any(t>ticks[-1]+1.e-9):
            raise ValueError("Unreceived evidence or invalid clock")
        x = np.interp(t[:,None]-np.arange(len(RIGID))/30.,ticks,z)
        x -= x[0].copy()
        y = (y[0]-y)*76./np.median(size)
        self.mass += x.T @ x
        self.drive += x.T @ y
        return len(x)


def coupling(body, face):
    return np.stack([np.convolve(v, face) for v in body])


def transfer(t, n, kernel):
    lag = t - np.arange(n) - .5
    return np.stack([np.interp(lag,np.arange(-1,len(w)+1),np.r_[0.,w,0.])
                     for w in kernel],axis=1)


def forecast(t, commands, kernel):
    delta = np.diff(commands,axis=0)
    return (transfer(t,len(delta),kernel)*delta).sum(axis=0) @ SCALE


def limits(origin):
    return -34.-min(0.,origin), 34.-max(0.,origin)


def reference(raw, origin):
    lo, hi = limits(origin)
    u = v = 0.
    values = []
    for d in raw:
        v = np.clip(d,max(-8.,v-7.,lo-u,(lo-u-4.)/2),min(8.,v+7.,hi-u,(hi-u+4.)/2))
        values.append(v)
        u += v
    return np.asarray(values)


def project(horizon, weights, ready, kernel, origin, preserve=True):
    """Approximate integer projections by linear constraints on rate changes.

    This is an offline diagnostic. Do not pass clocks or state from the evaluator.
    """
    n = int(np.floor(horizon))+3
    phase = np.arange(n)-horizon
    phi = features(n,horizon)
    body = np.clip((ready[:,:3].sum(1)-.45)/.32,-1.5,1.5)
    raw = (phi @ weights[:10])[:,None]+ np.outer(phi @ weights[10:20],body)
    maps = np.stack([transfer(horizon+offset,n,kernel) for offset in (0.,1.)])
    change = np.zeros_like(raw)
    # Reference and constraints are independent by joint. In this proxy, always
    # use seven counts of slew. Actual reissue keeps the gate's stricter limit.
    eye = np.eye(n)
    first = eye - np.eye(n,k=-1)
    second = np.diff(np.pad(eye,((1,1),(0,0))),n=2,axis=0)
    travel = np.tril(np.ones_like(eye))
    A = np.vstack([eye,first,travel,travel+eye])
    j = int(np.sum(phase < -5.))
    for i in range(3):
        baseline = reference(raw[:,i],origin[i])
        lo,hi = limits(origin[i])
        lower,upper = (np.repeat(z,n) for z in ([-8.,-7.,lo,lo-4.],[8.,7.,hi,hi+4.]))
        keep = (abs(A[:,j:])>0).any(1)
        at = (A@baseline)[keep]
        bounds = LinearConstraint(A[keep,j:], (lower[keep]-at).clip(max=0.), (upper[keep]-at).clip(min=0.))
        C = maps[:,:,i]
        # Match two velocities and damp sharp bends in both rates and changes.
        metric = eye + second.T @ second
        if preserve:
            metric += 2.*np.ones_like(eye)
        H = (metric + 80.*C.T@C)[j:,j:]
        b = (80.*C.T@(C@baseline + 6.))[j:]
        out = minimize(lambda x:(.5*x@H@x + b@x,H@x+b),np.zeros(n-j),jac=True,
                       method="SLSQP",constraints=[bounds],options={"ftol":1.e-7})
        if not out.success or not np.isfinite(out.x).all():
            raise RuntimeError(out.message)
        # Recenter only the edited window. Keep live differences from static body.
        change[j:,i] = baseline[j:]+out.x-raw[j:,i]
    return change
