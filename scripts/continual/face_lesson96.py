"""Learn the vertical response of the observed tool. No simulation or actuators."""
from math import isfinite,tanh

W=48
MODES=("carry","reset","frozen","reverse")


def clip(x,a=2.):
    return min(a,max(-a,x))


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def avg(x):
    return (x[0]+x[1]+x[2])/3.


class Skill:
    def __init__(self,weights,mode="carry"):
        self.w=list(map(float,weights))
        if len(self.w)!=W or not all(map(isfinite,self.w)) or mode not in MODES:
            raise ValueError("bad policy")
        self.mode=mode
        self.n=0
        self.weights=[0.]*9

    def save(self):
        return [*self.weights,self.n]

    def restore(self,state):
        if (len(state)!=10 or not all(map(isfinite,state)) or max(map(abs,state[:-1]))>20.
             or state[-1]<0 or int(state[-1])!=state[-1]):
            raise ValueError("bad memory")
        self.weights=list(map(float,state[:-1]))
        self.n=int(state[-1])

    def start(self):
        return Drive(self)


class Drive:
    def __init__(self,skill):
        self.memory=Skill(skill.w,"reset") if skill.mode=="reset" else skill
        self.past=[0.]*9
        self.reading=None
        self.speed=0.
        self.errors=[]

    def read(self,h,v,y,t,fresh,ref,u,q,dq):
        if (any(len(row)!=3 for row in (ref,u,q,dq)) or
                not all(map(isfinite,(h,v,y,t,*ref,*u,*q,*dq)))):
            raise ValueError("expected finite optical and public pitch measurements")
        self.past=[(.50*u[0]+.32*u[1]+.18*u[2])/6.,*self.past[:8]]
        past=self.past
        m=self.memory
        if fresh:
            self.speed=0.
            if self.reading is not None:
                last,then=self.reading
                dt=t-then
                if .010<=dt<=.100:
                    self.speed=clip((y-last)/(.20*dt))
                    norm=dot(past,past)
                    if norm>=.04:
                        error=self.speed-dot(m.weights,past)
                        self.errors.append(error)
                        if m.mode!="frozen":
                            change=.39*clip(error,1.6)/(.8+norm)
                            m.weights=[w+change*u0 for w,u0 in zip(m.weights,past,strict=True)]
                            m.n+=1
            self.reading=(y,t)
        sign=-1. if m.mode=="reverse" else 1.
        a=clip(sign*dot(m.weights[2:],past[:-2]))
        b=clip(sign*dot(m.weights[4:],past[:-4]))
        z,v0=clip((h-.065)/.10),clip(v/1.4)
        x=[1.,z,v0,abs(v0),z*v0,avg(ref)/20.,avg(u)/6.,
           clip((avg(ref)-avg(q))/14.),clip(avg(dq)/5.),clip(y/.014),
           self.speed,a,b,z*b,v0*a,(u[0]-u[2])/10.]
        return [18.*tanh(dot(x,m.w[k:k+16])/6.) for k in (0,16,32)]
