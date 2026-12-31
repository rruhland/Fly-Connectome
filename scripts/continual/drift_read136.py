"""A context-to-coefficient readout acquired by broad practice."""
from math import isfinite


class Flow:
    """One early horizontal movement estimate per attempted drop."""
    def __init__(self):
        self.origin=self.last=None
        self.n=0
        self.total=0.

    def add(self,stamp,dx):
        if not isfinite(stamp) or not isfinite(dx):
            raise ValueError("invalid cue")
        if self.last is not None and stamp<=self.last:
            raise ValueError("non-increasing receipt")
        if self.origin is None:
            self.origin=stamp
        elif stamp-self.origin<=.135:
            self.total+=max(-.5,min(.5,dx))
            self.n+=1
        self.last=stamp

    def estimate(self):
        return None if self.n<2 else self.total/self.n


class Context:
    def __init__(self):
        self.mean=0.
        self.n=0

    def add(self,value):
        if value is None:
            return
        if not isfinite(value) or abs(value)>.5:
            raise ValueError("bad measurement")
        self.n+=1
        self.mean+=(value-self.mean)/min(3,self.n)

    def read(self):
        return max(-1.5,min(1.5,self.mean/.17))

    def restore(self,state):
        x,n=state
        if not isfinite(x) or abs(x)>.5 or int(n)!=n or n<0:
            raise ValueError("invalid memory")
        self.mean=float(x)
        self.n=int(n)

    def save(self):
        return [self.mean,self.n]


def condition(w,context):
    if len(w)!=120 or not all(map(isfinite,w)) or not -1.5<=context<=1.5:
        raise ValueError("invalid experience")
    return [a+context*b for a,b in zip(w[:48],w[72:],strict=True)]
