"""Stock-arm boundary-value problem with native torque-limited multiple shooting."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import subprocess

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .tt29_rally_physics import NOMINAL_NO_LOAD
from .tt88_inverse_body import Body


@lru_cache(maxsize=1)
def kernel():
    temp=TemporaryDirectory(prefix='tt186-native-'); so=Path(temp.name)/'segments.so'
    p=Path(mujoco.__file__).parent; lib=next(p.glob('libmujoco.so.*'))
    source=Path(__file__).with_name('tt186_segments.cpp')
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC','-I',str(p/'include'),str(source),str(lib),'-o',str(so)],check=True)
    f=ctypes.CDLL(str(so)).tt186_segment
    f.argtypes=[ctypes.c_void_p]*8+[ctypes.c_double]+[ctypes.c_int]*2+[ctypes.c_void_p]*2+[ctypes.c_int]*2+[ctypes.c_void_p]*2
    f.restype=None
    return f,temp


class Drive:
    def __init__(self,a):
        self.body=Body(a); self.m=self.body.m; self.start=self.body.d;self.work=mujoco.MjData(self.m)
        self.nq,self.nv=self.m.nq,self.m.nv; self.n=self.nq+self.nv+6;self.t=2*self.nv+6
        self.micro=self.body.itr
        self.starting=np.r_[self.start.qpos,self.start.qvel,self.start.ctrl]
        self.common=(self.m._address,self.start._address,self.work._address,self.body.v.ctypes.data,self.body.p.ctypes.data,
                     self.body.step.ctypes.data,self.body.lo.ctypes.data,self.body.hi.ctypes.data,NOMINAL_NO_LOAD,self.micro,self.body.racket)
        self.f=kernel()[0]

    def motion(self,initial,u,micro=None):
        u=np.ascontiguousarray(u,dtype=np.float64); start=None if initial is None else np.ascontiguousarray(initial,dtype=np.float64)
        n=len(u)
        out=np.empty(self.n+12); stats=np.empty(15)
        self.f(*self.common,None if start is None else start.ctypes.data,u.ctypes.data,n,self.micro if micro is None else micro,
               out.ctypes.data,stats.ctypes.data)
        return out[:self.n],out[self.n:],stats

    def plus(self,base,tangent):
        q=base[:self.nq].copy()
        mujoco.mj_integratePos(self.m,q,np.ascontiguousarray(tangent[:self.nv]),1.)
        return np.r_[q,base[self.nq:]+tangent[self.nv:]]

    def minus(self,base,value):
        tangent=np.empty(self.nv)
        mujoco.mj_differentiatePos(self.m,tangent,1.,np.ascontiguousarray(base[:self.nq]),np.ascontiguousarray(value[:self.nq]))
        return np.r_[tangent,value[self.nq:]-base[self.nq:]]


def patch(terminal,ball,sign):
    c=terminal[:3]; n=sign*terminal[3:6]; rel=ball-c
    gap=float(rel@n); planar=rel-gap*n
    v=terminal[9:12]+np.cross(terminal[6:9],planar+.006*n)
    return n,gap,float(np.linalg.norm(planar)),v


class Target:
    def __init__(self,b,iv,n,vo,sign,*,gap=.024,rad=.051,control=None,eco=.66):
        self.b,self.iv,self.n,self.vo=map(np.asarray,(b,iv,n,vo));self.sign=sign
        self.gap,self.rad,self.control,self.eco=gap,rad,control,eco

    def __call__(self,x):
        n,g,r,v=patch(x,self.b,self.sign)
        if self.control is not None:
            y=self.control
            return np.r_[(x[:3]-y[:3])*130,(x[3:6]-y[3:6])*6,(x[6:9]-y[6:9])*.13,(x[9:12]-y[9:12])*2.9]
        pred=self.iv+(1.+self.eco)*max(0.,(v-self.iv)@n)*n
        # Estimate for adjudicating an optimization direction, not a scored hit.
        return np.r_[150*(g-self.gap),90*max(0.,r-self.rad),(n-self.n)*5.8,
                     (pred-self.vo)*[1.15,1.4,1.6]]

    def description(self,x):
        n,g,r,v=patch(x,self.b,self.sign);vo=self.iv+(1.+self.eco)*max(0.,(v-self.iv)@n)*n
        return dict(center=x[:3].tolist(),normal=n.tolist(),gap_m=g,radius_m=r,patch_velocity=v.tolist(),
                    approximated_outgoing=vo.tolist(),weighted_terminal_error=float(np.linalg.norm(self(x))))


def restore_once(drive,u,last,target):
    """One fixed, bounded minimum-norm correction on the true continuous rollout."""
    old=u.copy(); z=old.ravel(); val=lambda q:target(drive.motion(None,q.reshape(old.shape),last)[1]);r=val(z)
    jac=np.empty((len(r),len(z)))
    for i in range(len(z)):
        d=-3.e-5 if z[i]>.7999 else 3.e-5
        q=z.copy();q[i]+=d;jac[:,i]=(val(q)-r)/d
    raw=-jac.T@np.linalg.solve(jac@jac.T+.03*np.eye(len(r)),r)
    if max(abs(raw))>.18:raw*=.18/max(abs(raw))
    decision=min([(float(np.linalg.norm(r)),z)]+[(float(np.linalg.norm(val(q))),q)
                 for gain in (1.,.5) for q in [np.clip(z+gain*raw,-.8,.8)]],key=lambda x:x[0])
    return decision[1].reshape(old.shape),dict(before=float(np.linalg.norm(r)),after=decision[0],
                    rms_rate_change=float(np.sqrt(np.mean((decision[1]-z)**2))))


def solve(drive,seed,last,target,*,max_eval=42,restore=False):
    """Optimize each tick's five commands and full causal (q, v, reference) knots.

    Native inverse-dynamics constraints are condensed into exact piecewise
    forward transitions. A final single native trajectory must attain the patch.
    """
    k=len(seed);cuts=np.r_[0,np.arange(6,k-2,6),k];m=len(cuts)-1;w=drive.t
    baseline=[drive.starting];final=[]
    for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:],strict=True)):
        q,p,s=drive.motion(baseline[-1],seed[a:b],last if j==m-1 else drive.micro)
        baseline.append(q);final.append(p)
    x0=np.r_[np.asarray(seed).ravel(),np.zeros((m-1)*w)]
    size=len(target(final[-1]));nd=5*k
    # position/twist/reference node mismatch cannot become a free reset.
    scale=np.r_[np.full(drive.nv,120.),np.full(drive.nv,14.),np.full(6,110.)]
    graph=lil_matrix(((m-1)*w+size+nd,len(x0)),dtype=np.int8)
    def section(j):return slice(nd+j*w,nd+(j+1)*w)
    for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:],strict=True)):
        r=slice(j*w,(j+1)*w) if j<m-1 else slice((m-1)*w,(m-1)*w+size)
        graph[r,5*a:5*b]=1
        if j:graph[r,section(j-1)]=1
        if j<m-1:graph[r,section(j)]=1
    graph.setdiag(1,k=-((m-1)*w+size))
    def residual(x):
        U=x[:nd].reshape(k,5)
        out=[]
        for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:],strict=True)):
            ini=None if j==0 else drive.plus(baseline[j],x[section(j-1)])
            q,p,_=drive.motion(ini,U[a:b],last if j==m-1 else drive.micro)
            if j<m-1:
                want=drive.plus(baseline[j+1],x[section(j)])
                out.append(scale*drive.minus(want,q))
            else:out.append(target(p))
        # Break redundant solutions; magnitude is tiny against gap/impact residual.
        out.append(.018*(x[:nd]-x0[:nd]));return np.concatenate(out)
    low=np.r_[np.full(nd,-.8),np.full(len(x0)-nd,-np.inf)]; high=-low
    res=least_squares(residual,x0,bounds=(low,high),jac_sparsity=graph.tocsr(),method='trf',
                      diff_step=2.0e-5,max_nfev=max_eval,ftol=2.e-5,gtol=1.e-5,xtol=1.e-5,
                      tr_options={'maxiter':60,'atol':2.e-5,'btol':2.e-5},x_scale='jac')
    u=res.x[:nd].reshape(k,5);correction=None
    if restore:u,correction=restore_once(drive,u,last,target)
    _,p,s=drive.motion(None,u,last)
    pad=np.r_[np.full(drive.nv,1.),np.full(drive.nv,1.),np.full(6,1.)]/scale
    defects=res.fun[:(m-1)*w].reshape(m-1,w)*pad
    cont=np.max(abs(defects),axis=0) if len(defects) else np.zeros(w)
    count=(k-1)*drive.micro+last
    obs=dict(nfev=res.nfev,casts=np.asarray(cuts,dtype=int).tolist(),status=res.status,cost=float(res.cost),
             exact_continuous=target.description(p),baseline=target.description(drive.motion(None,seed,last)[1]),
             defects=dict(max_position_tangent=float(max(cont[:drive.nv])),max_velocity=float(max(cont[drive.nv:2*drive.nv])),
                          max_reference=float(max(cont[2*drive.nv:]))),
             peak_force_nm=s[5:10].tolist(),torque_clip_fraction=(s[10:]/count).tolist(),
             peak_reference_rate=s[:5].tolist(),min_rate_margin=float(.8-max(s[:5])),
             rate_difference_rms=float(np.sqrt(np.mean((u-seed)**2))),feasibility_correction=correction)
    return u,obs
