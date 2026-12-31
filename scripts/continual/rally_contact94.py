"""CL2094. Public face-plane observations, labels and chronological prediction."""
import numpy as np
from . import arrival_clock as cam

WINDOWS = ("early","fixed","plane","closure")
STEP = .022


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)


def triad(a):
    normal = unit(a[...,3:])
    normal = np.where(normal[...,1:2] < 0.,-normal,normal)
    h = unit(np.stack([normal[...,1],-normal[...,0],np.zeros_like(normal[...,0])],axis=-1))
    return np.stack((h,np.cross(h,normal),normal),axis=-2)


def basis(body,q):
    arm,shift = body
    pose = arm.pose(q)
    pose[:,:3] += shift
    return pose


def at(f,j):
    dt = (np.asarray(j)/60.-f[2])[...,None]
    v = np.asarray(f[3:])
    a = [0.,0.,-9.81]-.13*np.linalg.norm(v)*v
    return [f[0],cam.PLANE,f[1]]+dt*(v+.5*dt*a)


def label(body,x,q):
    """A retrospective crossing, computed without grade or native timing."""
    if len(q)<7:
        return None
    obs = [(i,p) for i,p in enumerate(x) if p is not None and -1.39<p[1]<-1.12 and p[4]<-1.2]
    if not obs:
        return None
    i,p = obs[-1]
    f = cam.flight(p,bounced=True)[0]
    f[2] += i/60.
    # Extend only over the recorded encoder samples of the approaching drive.
    pose = basis(body,q)
    ball = at(f,np.arange(len(q)))
    d = np.sum(triad(pose)[:,2]*(ball-pose[:,:3]),axis=1)-STEP
    steps = np.arange(len(q)-1)
    valid = np.flatnonzero((steps>=i-1)&(d[:-1]>=0.)&(d[1:]<0.))
    if not len(valid):
        return None
    k = valid[0]
    t = d[k]/(d[k]-d[k+1])
    a = pose[k]*(1.-t)+t*pose[k+1]
    frame = triad(a)
    error = frame[:2]@(at(f,k+t)-a[:3])
    return dict(error=error,contact=k+t,q=q[k]*(1.-t)+q[k+1]*t,
                f=f,frame=frame,side=np.sign(a[4]))


def updated(f,k,x):
    if x is None or x[1]<=cam.PLANE or x[4]>=-1.25:
        return np.asarray(f)
    try:
        v = cam.flight(x,bounced=x[5]>.2 or (x[1]<-.95 and x[2]>.90))[0]
    except ValueError:
        return np.asarray(f)
    v[2]+=k/60.
    return v


def closure(k,f,pose):
    """First-order closing time from the current face and measured depth velocity."""
    gap = cam.PLANE - pose[-1,1]
    delta = (pose[-1,1]-pose[-3,1])/2.
    h = (gap - f[4]*(f[2]-k/60.))/max(.028,delta-f[4]/60.)
    return np.clip(h,0.,24.)


def read(body,forecast,x,q,ref,k,pose=None):
    q,ref = np.asarray(q),np.asarray(ref)
    f = np.array(forecast)
    if pose is None:
        pose = basis(body,q[k-2:k+1])
    else:
        pose = pose[k-2:k+1]
    current = updated(f,k,x[k])
    h = closure(k,current,pose)
    return dict(f=f,g=current,k=k,h=h,q=q[k].copy(),dq=(q[k]-q[k-2])/2.,
                lag=ref[k]-q[k],rate=(ref[k]-ref[k-2])/2.,pose=pose[-1].copy())


def trigger(mode,k,h,f):
    if mode=="early":
        return k==4
    if mode=="fixed":
        return k==12
    if mode=="plane":
        return f[2]*60.-k<=9.
    if mode=="closure":
        return h<=9.
    raise ValueError(mode)


def views(body,f,x,q,ref):
    poses = basis(body,q)
    keep = {}
    for k in range(4,len(q)):
        state = read(body,f,x,q,ref,k,poses)
        for mode in WINDOWS:
            if mode not in keep and trigger(mode,k,state["h"],f):
                keep[mode]=state
        if len(keep)==len(WINDOWS):
            break
    return keep


def key(body,s,*,optical=True):
    k,f,q = s["k"],s["f"],s["q"]
    g = s["g"] if optical else f
    side = -1. if f[0]<0 else 1.
    axes = np.array([side,1.,1.,1.,side])
    flip = np.array([side,1.,1.,side,1.,1.])
    raw = f*flip - [.20,1.,.42,.1,-3.6,0.]
    pose = s["pose"]
    dt = np.clip(g[2]*60.-k,-3.,18.)
    h = np.clip(dt+(cam.PLANE-pose[1])/max(.028,-g[4]/60.),0.,18.)
    guess = basis(body,q+h*s["dq"])[0]
    err = triad(guess)@(at(g,k+h)-guess[:3])
    arm = q.copy()
    arm[4]+=.7367
    feature = np.r_[raw/[.14,.11,.10,.75,1.,1.2],
        (arm*axes)/[.85,.78,.72,.98,.8],s["dq"]*axes/.035,
        s["lag"]*axes/.095,s["rate"]*axes/.050,
        (h-9.)/5.,err*[side,1.,1.]/[.080,.09,.145],guess[3:]*[side,1.,1.]/.55]
    if optical:
        delta = (g-f)*flip
        delta[:2] -= delta[2]*(g[[3,5]]*flip[[3,5]])
        feature = np.r_[feature,delta/[.035,.045,.033,.35,.46,.49]]
    return np.clip(feature,-4.,4.),side


class Map:
    """Local linear readout over completed public movements only."""
    def __init__(self):
        self.keys,self.values = [],[]

    def add(self,key,value):
        self.keys.append(np.array(key))
        self.values.append(np.array(value))

    def predict(self,key):
        d = np.array(self.keys)-key
        r = np.einsum("ij,ij->i",d,d)
        n = min(95,len(d))
        j = np.argpartition(r,n-1)[:n]
        w = np.exp(-2.5*r[j]/max(2.,np.median(r[j])))
        a = np.column_stack((np.ones(n),d[j]))
        reg = np.eye(a.shape[1])*.22
        reg[0,0]=0.
        b = np.linalg.solve(a.T@(a*w[:,None])+reg,np.eye(len(reg))[0])
        coef = w*(a@b)
        return coef@np.array(self.values)[j]
