"""Causal preference from one cue and memories of owned attempts.

Use only the first active view to commit to a feedback function. Update
response information from later public views and acknowledgments. There
is no release, game, start authorization, court or contact detector here.
"""
from math import isfinite,sqrt

INPUTS=10
WIDTH=12
OPTIONS=6


def bounded(x,span):
    return min(span,max(-span,x))


def view(h,v,dt,age,x,dx):
    if not (all(map(isfinite,(h,v,dt,age,x,dx))) and .010<=dt<=.100 and age>=0):
        raise ValueError("invalid optical interval")
    # Express the uncertain first secant as well as two ballistic features.
    speed=v-4.905*dt
    incoming=sqrt(max(0.,speed*speed+19.62*(h-.021)))
    return tuple(map(float,(h,v,h-v*dt,dt,age,bounded(x,.13),bounded(dx,.45),
                  incoming,(speed+incoming)/9.81-age,incoming/9.81-speed/9.81+age)))


class Exposure:
    """Compress a previous arc and the arm's first measured response."""
    def __init__(self,cue):
        self.cue=cue
        self.n=0
        self.apex=-1.
        self.body=None
        self.face=[]
        self.later=-1.
        self.counter=0
        self.time=None
        self.first=0.
        self.last_v=None

    def read(self,h,v,y,t,fresh,q,dq,ref):
        if any(len(z)!=3 for z in (q,dq,ref)) or not all(map(isfinite,(h,v,y,t,*q,*dq,*ref))):
            raise ValueError("invalid observation")
        if self.n==5:
            # Observed joint response per acknowledged reference excursion.
            self.body=tuple(a/(4.+abs(b))*(1 if b>=0 else -1) for a,b in zip(q,ref,strict=True))
        self.n+=1
        if self.time is None:
            self.time=t
        if fresh:
            dt=t-self.time
            if dt<=.19:
                self.apex=max(self.apex,h+y)
                self.face.append(y)
            if .24<dt<.52:
                self.later=max(self.later,h+y)
            if self.last_v is not None and v-self.last_v>1.:
                if self.counter==0:
                    self.first=dt
                self.counter+=1
            self.last_v=v

    def lesson(self):
        if self.body is None or self.apex<0. or len(self.face)<2:
            return None
        h,v,_,dt,age,x,_,speed,*_=self.cue
        return tuple(map(float,(self.apex,sqrt(19.62*max(.0,self.apex-.021))-speed,
                x,self.first,max(.0,self.later),max(self.face)-min(self.face),
                self.face[-1]-self.face[0],*self.body,speed,age)))


class Memory:
    def __init__(self):
        self.state=[0.]*WIDTH
        self.count=0

    def save(self):
        return [*self.state,self.count]

    def restore(self,z):
        if (len(z)!=WIDTH+1 or not all(map(isfinite,z)) or int(z[-1])!=z[-1] or z[-1]<0
             or max(map(abs,z[:-1]))>64.):
            raise ValueError("invalid history")
        self.state=list(map(float,z[:-1]))
        self.count=int(z[-1])

    def add(self,lesson):
        if lesson is None:
            return
        if len(lesson)!=WIDTH or not all(map(isfinite,lesson)) or max(map(abs,lesson))>64.:
            raise ValueError("invalid lesson")
        a=1./min(3,self.count+1)
        self.state=[x+a*(y-x) for x,y in zip(self.state,lesson,strict=True)]
        self.count+=1

    def info(self,cue):
        if len(cue)!=INPUTS or not all(map(isfinite,cue)):
            raise ValueError("invalid cue")
        now=list(cue)
        if self.count:
            speed=sqrt(max(0.,19.62*(self.state[0]-.021)))
            correction=bounded(speed-now[7],.7)
            current=now[8]+(1.5*correction)/9.81
            rest=(1.,*self.state,correction,current,now[0]-self.state[0],now[5]-self.state[2])
        else:
            rest=[0.]*(WIDTH+5)
        return tuple(now)+tuple(rest)


def predict(forest,info):
    """Portable evaluator for the exported regression trees."""
    if not forest or len(info)!=INPUTS+WIDTH+5 or not all(map(isfinite,info)):
        raise ValueError("missing policy features")
    import struct
    # Match training decisions at exact split boundaries.
    fmt="<"+str(len(info))+"f"
    x=struct.unpack(fmt,struct.pack(fmt,*info))
    votes=[0.]*OPTIONS
    for tree in forest:
        i=0
        for _ in range(64):
            feature,boundary,left,right,*scores=tree[i]
            if left<0:
                for k,u in enumerate(scores):
                    votes[k]+=u
                break
            i=int(left if x[int(feature)]<=boundary else right)
        else:
            raise ValueError("invalid depth")
    return tuple(v/len(forest) for v in votes)


def choose(forest,info):
    scores=predict(forest,info)
    return max(range(OPTIONS),key=scores.__getitem__)
