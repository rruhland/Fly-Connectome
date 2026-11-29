"""A body-only, rate-limited feedback tracker for a publicly observed contact corridor."""
from dataclasses import dataclass

import numpy as np

from .tt184_contact_basin import DT
from . import tt88_inverse_body as drive

H=3
WIDTH=np.array([.010,.010,.010,.070,.070,.070,.16,.16,.18])
SCALE=np.array([.024,.028,.024,.16,.16,.16,.44,.48,.42])
DELTA=.16


def propagate(x,dt):
    x=np.asarray(x,dtype=float)
    return np.r_[x[:3]+dt*x[3:]+[0.,0.,-4.905*dt*dt],x[3:]+[0.,0.,-9.81*dt]]


def projected(x,y=-1.53):
    return propagate(x,np.clip((y-x[1])/(.98*x[4]),0.,.5))


def unit(n):
    return n/max(np.linalg.norm(n),1.e-10)


def axis(n):
    u=unit(np.array([0.,0.,1.])-n*n[2])
    return np.stack([np.cross(n,u),u],axis=1)


def imu(qv,uv,ik):
    p,R,J,W=ik.frame(qv[:5],True)
    n=R[:,2]
    u=axis(n)@uv
    return np.r_[p+u,n,J@qv[5:10]+np.cross(W@qv[5:10],u)]


@dataclass
class Corridor:
    height: float
    x_lane: float
    depth: float
    uv: np.ndarray
    phases: np.ndarray
    values: np.ndarray
    templates: np.ndarray

    def remain(self,x):
        return (self.depth-x[1])/min(x[4],-1.0)

    def query(self,tau):
        if not np.isfinite(tau):raise ValueError('Invalid public phase')
        lo=self.phases[0];hi=self.phases[-1]
        t=np.clip(tau,lo,hi)
        x=np.array([np.interp(t,self.phases,v) for v in self.values.T])
        r=np.array([np.interp(t,self.phases,v) for v in self.templates.T])
        return x,r


def prepare(library,ik):
    out=[]
    for donor in library['rows']:
        context=donor['rows']
        t=donor['delivered']['near_contact']['time']/DT
        times=np.array([r['t'] for r in context])
        measurements=[r for r in context if r['x'] is not None and r['x'][4]<-1. and t-22<=r['t']<t]
        if len(measurements)<6:
            raise ValueError('No sufficiently dense public trajectory before the paid stroke')
        recent=measurements[-1]
        xx=propagate(recent['x'],(t-recent['t'])*DT)
        last=max((v for v in context if v['t']<=t),key=lambda j:j['t'])
        pp,R,J,W=ik.frame(np.asarray(last['q'])[:5],True)
        uv=axis(R[:,2]).T@(xx[:3]-pp)
        if np.linalg.norm(uv)>.052:
            uv*=.052/np.linalg.norm(uv)
        phases=[]; values=[]; templates=[]
        for r in context:
            k=r['t']
            if not t-23<=k<=t:
                continue
            before=next((m for m in reversed(measurements) if m['t']<=k),None)
            if before is None:continue
            ray=propagate(before['x'],(k-before['t'])*DT)
            f=imu(np.r_[r['q'][:5],r['velocity'][:5]],uv,ik)
            f[:3]-=ray[:3]
            phases.append((t-k)*DT)
            values.append(f)
            templates.append(r['ref'][:5])
        if len(phases)<8:
            raise ValueError('Did not recover enough dynamics for a full tube')
        i=np.argsort(phases)
        out.append(Corridor(donor['spec']['height'],donor['spec']['x'],float(xx[1]),uv,np.array(phases)[i],
                            np.asarray(values)[i],np.asarray(templates)[i]))
    return out


def choose(x,tubes):
    if x is None or not (-1.18 < x[1] < -.72 and x[4]<-2.25 and x[2]>.78):
        return None
    deep=projected(x)
    if not (.19 < abs(deep[0]) < .37 and .935 < deep[2] < 1.022):
        return None
    kept=[v for v in tubes if v.x_lane*deep[0]>0 and .060<v.remain(x)<.285]
    if not kept:return None
    return min(kept,key=lambda v:((deep[0]-v.x_lane)/.070)**2+((deep[2]-v.height)/.046)**2)


class Tracker:
    def __init__(self,arena,library):
        body=drive.Body(arena)
        self.model=drive.PlantFit(body)
        if self.model.coeff is None:raise ValueError('Missing stock actuator inverse model')
        self.ik=drive.tt72.FullPose(arena)
        self.tubes=prepare(library,self.ik)
        self.eye=np.eye(5)

    def forward(self,state,U):
        P=np.broadcast_to(state,(len(U),15)).copy()
        for _ in range(H):P=self.model.next(P,U)
        return P

    def controls(self,state,x,learned):
        tau=learned.remain(x)
        q=state[:5];ref=state[10:]
        # Track the learned *whole phase history* in a moving relative frame.
        # Nominal root follows the next two paid references. Changes then track
        # a near-future pose, normal, and full patch velocity corridor.
        f,goal0=learned.query(tau-DT)
        f,future=learned.query(tau-H*DT)
        x_next=propagate(x,H*DT)
        want=f.copy()
        want[:3]+=x_next[:3]
        # A local position retarget maps the ball's fresh translation back to
        # reference space without memorizing an absolute pose target.
        pp,RR,J,W=self.ik.frame(q,True)
        q_goal=imu(np.r_[q,state[5:10]],learned.uv,self.ik)
        fix=J.T@np.linalg.solve(J@J.T+.12**2*np.eye(3),np.clip(want[:3]-q_goal[:3],-.050,.050))
        u=np.clip((goal0-ref)/self.model.stride,-.8,.8)
        if tau>learned.phases[-1]+.02:
            u=np.clip(u+.22*fix/self.model.stride,-.8,.8)
        U=np.clip(np.vstack([u,u+self.eye*DELTA,u-self.eye*DELTA]),-.8,.8)
        reach=self.forward(state,U)
        Z=np.stack([imu(s[:10],learned.uv,self.ik) for s in reach])
        den=np.diag(U[1:6]-U[6:])
        A=((Z[1:6]-Z[6:])/np.maximum(1.e-5,den[:,None])).T/SCALE[:,None]
        err=want-Z[0]
        excess=np.sign(err)*np.maximum(0.,abs(err)-WIDTH)/SCALE
        # Ridge joint command correction, not a new hardware limit.
        z=np.linalg.solve(A.T@A+.55*np.eye(5),A.T@excess)
        command=np.clip(u+np.clip(z,-.34,.34),-.8,.8)
        info=dict(remain=tau,target=want.tolist(),attained_now=q_goal.tolist(),predicted_base=Z[0].tolist(),
                  state_error=(want-Z[0]).tolist(),normalized_corridor_distance=float(np.linalg.norm(excess)),
                  seed_rate=u.tolist(),feedback_rate=command.tolist())
        return command,info

    def locked(self,state,x,tube):
        S=np.asarray(state).copy()
        y=np.asarray(x).copy()
        out=[]
        n=int(np.clip(np.ceil(tube.remain(x)/DT)+3,5,24))
        for _ in range(n):
            u,_=self.controls(S,y,tube)
            out.append(u)
            S=self.model.next(S[None],u[None])[0]
            y=propagate(y,DT)
        return np.asarray(out)
