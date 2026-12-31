"""Read a motor preference from past public responses. No cameras or devices.

A memory entry is made from one actual attempt. Store only what was available
in the public stream, including the consequences of a movement that missed.
"""
from math import isfinite, sqrt
import struct

from .drift_read136 import Flow
from .lift_bank123_memory import view, Exposure

OPTIONS=7
CAPACITY=12
CUE=10
FLIGHT=10
BODY=14
WIDTH=CUE+FLIGHT+BODY+OPTIONS
FEATURES=CUE+WIDTH+11
ROLES=("carry","uniform","last","first","reset")


def check(item,n):
    if len(item)!=n or not all(isfinite(x) and abs(x)<=1.e4 for x in item):
        raise ValueError("invalid public feature")
    return tuple(map(float,item))


class Recorder:
    def __init__(self,cue,index):
        if index not in range(OPTIONS):
            raise ValueError("invalid movement")
        self.cue=check(cue,CUE)
        self.base=Exposure(self.cue)
        self.index=index
        self.start=None
        self.flow=Flow()
        self.last_lateral=0.
        self.top=-1.
        self.bottom=None
        self.speeds=[]
        self.response=None
        self.peak=0.

    def read(self,h,v,x,dx,y,t,fresh,q,dq,ref):
        a=self.base
        a.read(h,v,y,t,fresh,q,dq,ref)
        if fresh:
            if self.start is None:
                self.start=t
            self.flow.add(t,dx)
            if t-self.start<=.135:
                self.last_lateral=x
                self.speeds.append(v)
            elif t-self.start<=.36:
                self.bottom=min(self.bottom if self.bottom is not None else h,h)
                self.top=max(self.top,h)
        if a.n==6:
            self.response=tuple(q)+tuple(dq)
        self.peak=max(self.peak,*(abs(u-b) for u,b in zip(ref,q,strict=True)))

    def finish(self):
        v=self.base.lesson()
        if v is None or self.response is None or not self.speeds:
            return None
        drift=self.flow.estimate()
        # First ten are observed launch and flight effects. Next fourteen are
        # measured body and visible blade response. Store the motor used too.
        flight=(v[0],v[1],v[3],v[4],float(drift is not None),drift or 0.,
                  self.last_lateral,max(self.speeds),self.bottom if self.bottom is not None else -1.,self.top)
        body=(*v[5:10],*self.response,self.peak,*self.base.face[:2])
        indicator=tuple(float(i==self.index) for i in range(OPTIONS))
        assert len(body)==BODY and len(flight)==FLIGHT
        return check(self.cue+flight+body+indicator,WIDTH)


def features(cue,item):
    now=check(cue,CUE)
    previous=check(item,WIDTH)
    a=previous[:CUE]
    f=previous[CUE:CUE+FLIGHT]
    speed=sqrt(max(0.,19.62*(f[0]-.021)))
    differences=[now[i]-a[i] for i in (0,1,3,4,5,6,7,8)]
    differences.extend((now[7]-speed,now[6]-f[5],now[0]-f[0]))
    return check(now+previous+tuple(differences),FEATURES)


def forest(trees,values):
    if not trees or len(values) not in (CUE,FEATURES):
        raise ValueError("missing prediction")
    fmt="<"+str(len(values))+"f"
    x=struct.unpack(fmt,struct.pack(fmt,*values))
    scores=[0.]*(OPTIONS+int(len(values)>CUE))
    for tree in trees:
        i=0
        for step in range(32):
            row=tree[i]
            if row[2]<0:
                if len(row)!=4+len(scores):
                    raise ValueError("malformed output")
                for j in range(len(scores)):
                    scores[j]+=row[4+j]
                break
            i=int(row[2] if x[int(row[0])]<=row[1] else row[3])
        else:
            raise ValueError("excessive tree depth")
    return check([x/len(trees) for x in scores],len(scores))


class Memory:
    def __init__(self,role="carry"):
        if role not in ROLES:
            raise ValueError("unknown role")
        self.role=role
        self.entries=[]

    def add(self,entry):
        if entry is None or self.role=="reset":
            return
        v=check(entry,WIDTH)
        if self.role=="first" and self.entries:
            return
        n=1 if self.role in ("last","first") else CAPACITY
        self.entries=(self.entries+[v])[-n:]

    def save(self):
        return [list(x) for x in self.entries]

    def restore(self,rows):
        n=0 if self.role=="reset" else 1 if self.role in ("last","first") else CAPACITY
        if len(rows)>n:
            raise ValueError("history exceeds capacity")
        self.entries=[check(row,WIDTH) for row in rows]

    def score(self,cue,models):
        solo,pairs=models
        prior=forest(solo,check(cue,CUE))
        total=.42
        vote=[total*u for u in prior]
        matches=[]
        for age,z in enumerate(reversed(self.entries)):
            pred=forest(pairs,features(cue,z))
            w=1. if self.role=="uniform" else (.045+pred[-1]**2)*(.87**age)
            matches.append(w)
            total+=w
            for k in range(OPTIONS):
                vote[k]+=w*pred[k]
        return tuple(x/total for x in vote),matches

    def choose(self,cue,models):
        preference,_=self.score(cue,models)
        return max(range(OPTIONS),key=preference.__getitem__)
