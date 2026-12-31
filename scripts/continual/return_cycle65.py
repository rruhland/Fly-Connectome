"""CL2065. Public actuator-independent feedback. No camera or robot driver."""
from collections import deque
from math import cos, floor, isfinite, sin, tanh


def clamp(x,a=-2.,b=2.):
    return max(a,min(b,x))


def average(v):
    return sum(v)/3.


def inner(a,b):
    return sum(i*j for i,j in zip(a,b,strict=True))


class Skill:
    """Persist only a predictor learned from delayed observed sensory changes."""
    def __init__(self,weights,mode="carry"):
        if mode not in ("carry","frozen","reset","erase"):
            raise ValueError(mode)
        self.mode=mode
        self.w=list(map(float,weights))
        if len(self.w)!=72 or not all(map(isfinite,self.w)):
            raise ValueError("expected a finite rate map")
        self.weights=[[0.]*11 for _ in range(2)]
        self.n=0

    def start(self):
        return Drive(self)

    def save(self):
        return [self.n,*self.weights[0],*self.weights[1]]

    def restore(self,values):
        if (len(values)!=23 or not all(map(isfinite,values)) or values[0]<0
            or values[0]!=int(values[0]) or max(map(abs,values[1:]))>100.):
            raise ValueError("malformed sensory estimate")
        self.n=int(values[0])
        self.weights=[list(map(float,values[i:i+11])) for i in (1,12)]


class Drive:
    def __init__(self,skill):
        self.skill=skill
        self.weights=skill.weights if skill.mode!="reset" else [[0.]*11 for _ in range(2)]
        self.buffer=deque([None]*4,maxlen=4)
        self.hidden=[0.,0.]
        self.last=None
        self.drift=0.
        self.updates=0
        self.error=[]

    def reply(self,x):
        return [inner(w,x) for w in self.weights]

    def update(self,x,target,fresh):
        """Measure before writing. Never bridge a missing or expired sample."""
        old=self.buffer[0]
        if old is not None and fresh:
            key,forecast=old
            self.error.append([a-b for a,b in zip(target,forecast,strict=True)])
            if self.skill.mode!="frozen":
                eta=.32/(2.+inner(key,key))
                for row,actual in zip(self.weights,target,strict=True):
                    alpha=eta*clamp(actual-inner(row,key))
                    for i,v in enumerate(key):
                        row[i]+=alpha*v
                self.updates+=1
                if self.skill.mode!="reset":
                    self.skill.n+=1
        new=self.reply(x)
        self.buffer.append((x,new) if fresh else None)
        return list(map(clamp,new))

    def read(self,ref,rate,q,dq,height,velocity,offset,horizontal,fresh):
        if not all(len(v)==3 and all(map(isfinite,v)) for v in (ref,rate,q,dq)):
            raise ValueError("pitch observations")
        if (max(map(abs,ref))>34 or max(map(abs,rate))>8 or
            not all(map(isfinite,(height,velocity,offset,horizontal)))):
            raise ValueError("outside rate or sensing domain")
        w=self.skill.w
        z=clamp((height-.073)/.085)
        speed=clamp(velocity/1.30)
        change=clamp(speed-self.last) if self.last is not None and fresh else 0.
        self.last=speed
        if fresh:
            self.drift+=.46*(clamp(horizontal,-.40,.40)-self.drift)
        u,r=average(ref),average(rate)
        err=u-average(q)
        delta=average(dq)
        x=[1.,z,speed,abs(speed),clamp(z*speed),change,clamp(u/14.),clamp(r/5.),
           clamp(err/11.),clamp(delta/4.),clamp((rate[0]-rate[2])/9.)]
        a,b=self.update(x,[z,speed],fresh)
        theta=.765+.32*tanh(w[0])
        amplitude=1.30+.50*tanh(w[1])
        c,s=cos(theta)*amplitude,sin(theta)*amplitude
        p=[1.,z,speed,change,r/5.,delta/4.,a,b]
        l,h=self.hidden
        old=[c*l-s*h,c*h+s*l] if self.skill.mode!="erase" else [0.,0.]
        self.hidden=[tanh(v+.37*inner(w[j:j+8],p)) for j,v in zip((2,10),old)]
        def stop(room):
            return min(8.,room,floor(.5*(room+4.)))
        out=[]
        for j in range(3):
            features=[1.,z,speed,abs(speed),change,x[7],x[6],x[8],x[9],clamp((ref[j]-u)/15.),
                      clamp((rate[j]-r)/6.),*self.hidden,a,b,clamp(offset/.046),
                      clamp(self.drift/.16),x[4]]
            value=round(3.7*inner(w[18+j*18:36+j*18],features))
            lo=max(-stop(34.+ref[j]),rate[j]-4.)
            hi=min(stop(34.-ref[j]),rate[j]+4.)
            if lo>hi:
                raise ValueError("insufficient braking room")
            out.append(clamp(value,lo,hi))
        return out
