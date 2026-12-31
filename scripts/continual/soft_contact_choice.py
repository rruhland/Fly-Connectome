"""CL1959. Choose a learned feedback correction from the common public history."""
import numpy as np

from . import soft_contact as m, field_rates as rates


def evidence(ref, rate, q, dq, gap, speed):
    z = gap[:,None]/.1
    v = speed[:,None]
    energy = z + np.maximum(v-.16,0.)**2/1.962
    return np.concatenate([z,v,energy,ref/25.,rate/6.,q/18.,dq/5.,(ref-q)/10.],axis=1)


class Memory:
    def __init__(self, n):
        self.recent = np.zeros((7,n,18))
        self.engaged = np.zeros(n, dtype=bool)
        self.entry = np.zeros((n,2))

    def add(self, ref, rate, q, dq, gap, speed, active):
        row = evidence(ref, rate, q, dq, gap, speed)
        onset = active & ~self.engaged
        self.entry[onset] = row[onset,:2]
        self.engaged |= active
        self.recent[1:] = self.recent[:-1]
        self.recent[0] = row
        self.recent[0,~active] = 0.

    def values(self, i):
        h = self.recent[:,i,:]
        # Current feedback and the same lagged vector for each earlier read.
        return np.concatenate([h[0],self.entry[i],h[1:].transpose(1,0,2).reshape(len(i),-1)],axis=1)


class Trees:
    def __init__(self, feature, threshold, left, right, value, width):
        self.feature, self.threshold = feature, threshold
        self.left, self.right, self.value = left, right, value
        self.width = int(width)

    def score(self, x):
        t = np.arange(len(self.left))[None]
        at = np.zeros((len(x),len(self.left)),dtype=int)
        y = x[:,:self.width].astype(np.float32)
        for _ in range(self.left.shape[1]):
            j = self.feature[t,at]
            ended = j<0
            if ended.all():
                return self.value[t,at].mean(axis=1)
            a = y[np.arange(len(x))[:,None],np.maximum(j,0)]
            branch = np.where(a<=self.threshold[t,at],self.left[t,at],self.right[t,at])
            at = np.where(ended,at,branch)
        raise ValueError("Non-terminating tree")


class Choice:
    """Only the first divergence triggers classification. Four already acquired rates."""
    def __init__(self, parent, corrections, trees, count=1):
        self.parent = np.asarray(parent).reshape(1,3,rates.WIDTH)
        self.motors = [kind(w,count,history=True,parent=parent)
                       for kind,w in zip((m.Residual,m.Reserve,m.Deferred),corrections,strict=True)]
        self.trees = trees
        self.memory = Memory(count)
        self.choice = np.full(count,-1,dtype=int)

    def step(self,ref,rate,q,dq,gap,speed,active):
        args = ref,rate,q,dq,gap,speed,active
        self.memory.add(*args)
        raw = (self.parent*rates.basis(*args[:-1])).sum(axis=2)
        base = np.where(active[:,None],rates.bound(raw,ref,rate),0.)
        moves = np.stack([base,*[m.step(*args) for m in self.motors]],axis=1)
        new = (self.choice<0)&np.any(moves!=base[:,None],axis=(1,2))
        ix = np.flatnonzero(new)
        if len(ix):
            scores = self.trees.score(self.memory.values(ix))
            self.choice[ix] = scores.argmax(axis=1)
        return moves[np.arange(len(base)),np.maximum(0,self.choice)]

    def infer(self,ref,rate,q,dq,cue):
        return self.step(ref[None],rate[None],q[None],dq[None],
                         np.array([cue.height]),np.array([cue.speed]),np.array([True]))[0]
