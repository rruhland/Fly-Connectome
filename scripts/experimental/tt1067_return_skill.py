"""Turn a desired flight into joint rates with a transferred body and collision model."""
import numpy as np
from . import tt1065_rotary_transfer as A,tt1066_collision_transfer as C
from .tt4_transfer_trial import _read


def ballistic(points,g):
    h = np.asarray(points)
    t = (h[:,0]-h[-1,0])/60
    x = h[:,1:].copy()
    x[:,2] += .5*g*t*t
    p,v = np.linalg.lstsq(np.c_[np.ones(len(t)),t],x,rcond=None)[0]
    return p,v


def crossing(p,v,h,g):
    t = (v[2]+np.sqrt(max(0.,v[2]**2+2*g*(p[2]-h))))/g
    return max(0.,t)


class KeepUp:
    """Public observers only. No environment argument or access to the referee."""
    def __init__(self,limits,center,rise,role='carry'):
        self.center = np.array(center)
        self.rise = rise
        self.stride,self.lo,self.hi = [v[:5] for v in limits]
        self.role = role
        self.arm = A.Arm()
        self.e = .5 if role=='empty' else _read(C.MODEL)['restitution']
        self.g = 9.81
        self.bias = np.zeros(2)
        self.trials = 0
        self.online = role in ('carry','empty')
        self.reset()

    def state(self):
        return dict(e=self.e,g=self.g,bias=self.bias.tolist(),trials=self.trials)

    def reset(self):
        self.start = None
        self.h = []
        self.memory = []
        self.before = None
        self.t = -1
        self.last = None
        self.trim = np.zeros(5)
        self.hits = []

    def adapt(self):
        # The optical kink bounds the instant of contact. Average encoder
        # motion over that interval. Never read the referee contact time.
        p,v = ballistic(self.h,self.g)
        vin,point,i = self.before
        dt = (self.t-i)/60
        out = v.copy()
        out[2] += self.g*dt
        speed = (self.memory[i+1][2]-self.memory[i-1][2])*30
        obs = (out[2]-speed)/max(.4,speed-vin)
        self.hits.append([i,float(vin),float(speed),out.tolist(),float(obs)])
        if self.online and 0.<obs<1.35:
            self.e += .35*np.clip(obs-self.e,-.3,.3)
            drift = p[:2]-point[:2]
            self.bias = np.clip(.75*self.bias-.55*drift,-.04,.04)
            self.trials += 1
        self.before = None

    def update(self,x):
        if x is None:
            return
        if len(self.h)>=3 and x[5]>.25 and self.h[-1][3]<self.h[-2][3]:
            p,v = ballistic(self.h[-8:],self.g)
            i = int(self.h[-1][0])
            self.before = (v[2],p,i)
            self.h = []
        self.h.append([self.t,*x[:3]])
        if len(self.h)==5 and self.before is not None:
            self.adapt()
        if self.online and len(self.h)==10:
            t = (np.array(self.h)[:,0]-self.t)/60
            a = -2*np.polyfit(t,np.array(self.h)[:,3],2)[0]
            if 5<a<15:
                self.g += .55*(a-self.g)

    def step(self,x,q,ref):
        self.t += 1
        if self.start is None:
            self.start = np.array(q[:5])
            self.origin = self.arm.pose(self.start)[0]
            j = self.arm.tangent(self.start)[:5]
            self.inverse = np.linalg.solve(j.T@j+.02**2*np.eye(5),j.T)
        pose = self.arm.pose(q)[0]
        self.memory.append(pose)
        self.update(x)
        if self.role=='still':
            return np.zeros(6)
        if len(self.h)>=3:
            p,v = ballistic(self.h[-9:],self.g)
            t = crossing(p,v,self.center[2]+.026,self.g)
            if self.t-int(self.h[-1][0])<3:
                self.last = (t+self.h[-1][0]/60,p[:2]+v[:2]*t,v[:2],self.g*t-v[2])
        target = self.start.copy()
        if self.last is not None:
            at,point,v,speed = self.last
            remaining = at-self.t/60
            aim = np.sqrt(2*self.g*self.rise)
            # Request a return to the center of the practice area.
            desired = (self.center[:2]-point)/(2*aim/self.g)
            tilt = np.clip((desired-v)/max(1.,aim+speed)+self.bias,-.12,.12)
            xy = np.clip(.65*(point-self.center[:2]),-.045,.045)
            impulse = np.clip((aim-self.e*speed)/(1+self.e),-.07,.48)
            omega = np.pi*self.g/aim
            z = impulse/omega*np.sin(np.clip((.052-remaining)*omega,-np.pi,np.pi/2))
            target += self.inverse@np.r_[xy,z,tilt]
        self.trim = np.clip(.96*self.trim+.04*(ref[:5]-q[:5]),-.025,.025)
        cmd = np.clip(target+self.trim,self.lo,self.hi)-ref[:5]
        return np.r_[np.clip(cmd/self.stride,-.8,.8),0.]
