"""Learn first-order joint response and solve a short real-rail endpoint problem."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

DT=1/60.
LANES=5
RIDGE=.020
MOTION_WEIGHT=.05
SLEW_WEIGHT=.10
POSITION_SCALE=.04
RATE_SCALE=.70
POSE_SCALE=.65
VELOCITY_SCALE=3.
LAG_SCALE=.115
COMMAND_SCALE=.8
FEATURES=9
MAX_ITERATIONS=16


def pose(q,ready):
    return np.clip((q-ready)/POSE_SCALE,-2.5,2.5)


def inputs(q,v,r,u,last,ready):
    p=pose(q,ready);d=v/VELOCITY_SCALE;e=(r-q)/LAG_SCALE
    move=u/COMMAND_SCALE;pre=last/COMMAND_SCALE
    # Pose selects local affine dynamics. No SAPI/physics or inverse labels.
    return np.stack([np.ones_like(p),p,d,e,move,pre,p*d,p*e,p*move],axis=-1)


def transition_rows(q,ref,u,ready,paid_mask):
    q,ref,u=np.asarray(q)[:,:LANES],np.asarray(ref)[:,:LANES],np.asarray(u)[:,:LANES]
    if len(q)!=len(ref) or len(q)!=len(u) or len(q)!=len(paid_mask):
        raise ValueError('Clock/source mismatch')
    if len(q)<3:return np.empty((0,LANES,FEATURES)),np.empty((0,LANES)),np.empty(0,bool)
    v=(q[1:]-q[:-1])/DT
    X=inputs(q[1:-1],v[:-1],ref[1:-1],u[1:-1],u[:-2],np.asarray(ready)[:LANES])
    # Both current and realized next encoder samples belong to the public
    # paid interval. All-transition has no filter by action or task result.
    return X,v[1:],paid_mask[1:-1]&paid_mask[2:]


def accumulative(blocks):
    G={k:np.zeros((LANES,FEATURES,FEATURES)) for k in ('all','paid')}
    T={k:np.zeros((LANES,FEATURES)) for k in ('all','paid')}
    ledger=[]
    for source,X,Y,enabled in blocks:
        totals={}
        for k,m in (('all',np.ones(len(Y),bool)),('paid',enabled)):
            xx,yy=X[m],Y[m];n=len(xx)
            totals[k]=n
            if n:
                G[k]+=np.einsum('nlf,nlg->lfg',xx,xx)/n
                T[k]+=np.einsum('nlf,nl->lf',xx,yy)/n
        ledger.append(dict(id=source,transition_count=totals))
    W={k:np.linalg.solve(g+RIDGE*np.eye(FEATURES),T[k][...,None])[...,0] for k,g in G.items()}
    return W,G,T,ledger


def geometry(w,q,ready):
    p=pose(q,ready)
    bias=w[:,0]+p*w[:,1]
    a=(w[:,2]+p*w[:,6])/VELOCITY_SCALE
    b=(w[:,3]+p*w[:,7])/LAG_SCALE
    c=(w[:,4]+p*w[:,8])/COMMAND_SCALE
    d=w[:,5]/COMMAND_SCALE
    return bias,a,b,c,d


def advance(weights,q,v,ref,old,u,ready):
    n=np.sum(inputs(q,v,ref,u,old,ready)*weights,axis=-1)
    return q+DT*n,n


def forecast(weights,q,v,ref,old,commands,ready,stride,lo,hi):
    """Only observed or explicitly trialed commands drive this learned rollout."""
    for u in commands:
        q,v=advance(weights,q,v,ref,old,u,ready)
        ref=np.clip(ref+stride*u,lo,hi)
        old=u
    return q,v


def response(w,q,v,reference,last,ready,stride,h):
    """Affine terminal mapping at one measured pose, no nominal simulator."""
    bias,a,b,c,d=geometry(w,q,ready)
    # Column 0 is zero-control motion. Each remaining column is that same
    # real starting state under a single unit pulse in the modeled controls.
    pos=np.broadcast_to(q[:,None],(LANES,h+1)).copy()
    vel=np.broadcast_to(v[:,None],pos.shape).copy()
    ref=np.broadcast_to(reference[:,None],pos.shape).copy()
    prev=np.broadcast_to(last[:,None],pos.shape).copy()
    for k in range(h):
        u=np.zeros_like(pos);u[:,k+1]=1.
        vel=bias[:,None]+a[:,None]*vel+b[:,None]*(ref-pos)+c[:,None]*u+d[:,None]*prev
        pos+=DT*vel
        ref+=stride[:,None]*u
        prev=u
    free=np.stack((pos[:,0],vel[:,0]),axis=1)
    coeff=np.stack((pos[:,1:]-pos[:,0,None],vel[:,1:]-vel[:,0,None]),axis=1)
    return free,coeff


def project(rates,r,stride,lo,hi):
    """Sequential feasibility including the real accumulated command rail."""
    out=[];current=float(r)
    for x in rates:
        z=float(np.clip(current+stride*np.clip(x,-.8,.8),lo,hi))
        out.append((z-current)/stride);current=z
    return np.asarray(out)


def select(weights,q,v,ref,last,target,rate,ready,stride,lo,hi,h):
    """One bounded terminal least-squares solve per joint, replanned next tick."""
    zero,A=response(weights,q,v,ref,last,ready,stride,h)
    end_goal=np.stack((target,rate),axis=1)
    scale=np.array([POSITION_SCALE,RATE_SCALE])
    difference=np.eye(h)
    difference[1:,:-1]-=np.eye(h-1)
    I=np.eye(h)
    cumulative=np.tril(np.ones((h,h)))
    plans=[];statuses=[]
    for i in range(LANES):
        D=np.r_[A[i]/scale[:,None],np.sqrt(MOTION_WEIGHT)*I,np.sqrt(SLEW_WEIGHT)*difference]
        smooth=np.zeros(h);smooth[0]=last[i]
        rhs=np.r_[(end_goal[i]-zero[i])/scale,np.zeros(h),np.sqrt(SLEW_WEIGHT)*smooth]
        gram=D.T@D;linear=D.T@rhs
        unconstrained=np.linalg.solve(gram,linear)
        terms=observable_feasible(unconstrained,ref[i],stride[i],lo[i],hi[i],cumulative)
        if terms:
            ans=unconstrained
            statuses.append(dict(branch='unconstrained',iterations=0))
        else:
            nominal=project(unconstrained,ref[i],stride[i],lo[i],hi[i])
            rails=LinearConstraint(cumulative*stride[i],lo[i]-ref[i],hi[i]-ref[i])
            bounds=Bounds(np.full(h,-.8),np.full(h,.8))
            score=lambda u: float(.5*u@gram@u-linear@u)
            out=minimize(score,nominal,jac=lambda u:gram@u-linear,method='SLSQP',
                         bounds=bounds,constraints=[rails],options={'maxiter':MAX_ITERATIONS,'ftol':1.e-8})
            # Project only last-bit rail roundoff. An incomplete solver gets
            # no authority to make the returned candidate worse than its
            # deterministic feasible starting plan.
            sol=project(out.x,ref[i],stride[i],lo[i],hi[i])
            better=np.isfinite(sol).all() and score(sol)<score(nominal)
            ans=sol if better else nominal
            statuses.append(dict(branch='qp' if better else 'projected',iterations=int(out.nit),success=bool(out.success)))
        plans.append(ans)
    return np.asarray(plans).T,statuses


def observable_feasible(u,r,stride,lo,hi,cumulative):
    ref=r+stride*(cumulative@u)
    return bool(np.isfinite(u).all() and np.max(abs(u))<=.8 and np.all(lo<=ref) and np.all(ref<=hi))
