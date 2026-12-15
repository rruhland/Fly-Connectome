"""CL112. Local six-control forecasts from dense public transition experience."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl112_motion_memory')
PLAN = ROOT/'PROTOCOL.md'
H = 6
QUANTUM = 2*np.pi/4096
RATES = np.arange(1,8)*.01
ROLES = ('carry','frozen','cold','wins','faults','global','nearest','constant','reference')


def quantize(q):
    return np.rint(q/QUANTUM)*QUANTUM


def references(ref,tape,limits):
    stride,lo,hi = limits[:,:5]
    targets = ref[:5]+np.cumsum(tape[:,:5]*stride,axis=0)
    assert (targets>=lo-1.e-8).all() and (targets<=hi+1.e-8).all()
    return np.vstack([ref[:5],targets])


def features(prev,q,ref):
    """ref includes the current position and six targets from the proposed action."""
    prev,q = quantize(prev),quantize(q)
    assert ref.shape==(len(q),H+1,5)
    v = q-prev
    rates = RATES[None,None,:]
    guess = np.broadcast_to(q[:,:,None],(*q.shape,len(RATES))).copy()
    for step in ref[:,1:].transpose(1,0,2):
        guess += np.clip(step[:,:,None]-guess,-rates,rates)
    baseline = guess[:,:,3]
    future = np.diff(ref,axis=1).transpose(0,2,1)
    state = np.stack([q/2.,v/.045,(ref[:,0]-q)/.15],axis=2)
    other = np.concatenate([q/3.,v/.14],axis=1)
    x = np.concatenate([state,future/.075,(guess-q[:,:,None])/.24,
                        np.broadcast_to(other[:,None],(len(q),5,10))],axis=2)
    return x,baseline


@dataclass
class Stroke:
    launch: int
    win: bool
    earned: bool
    early_hit: bool
    end: int
    q: np.ndarray
    ref: np.ndarray

    def inputs(self,starts):
        starts = np.asarray(starts)
        return features(self.q[starts-1],self.q[starts],self.ref[starts[:,None]+np.arange(H+1)])

    def query(self):
        x,b = self.inputs([self.end-H])
        return x[0],b[0],self.ref[self.end]

    def transitions(self):
        starts = np.arange(1,self.end-H+1)
        x,b = self.inputs(starts)
        return x,quantize(self.q[starts+H])-b


class Memory:
    def __init__(self):
        self.store = []
        self.cache = None

    def observe(self,step):
        self.store.append(step.transitions())
        self.cache = None

    def matrix(self):
        if self.cache is None:
            self.cache = tuple(np.concatenate(v).transpose((1,0,2) if i==0 else (1,0))
                               for i,v in enumerate(zip(*self.store,strict=True)))
        return self.cache

    def predict(self,query,method='local'):
        x,prior,ref = query
        if method=='reference':
            return ref
        if method=='constant' or not self.store:
            return prior
        bank,labels = self.matrix()
        if method=='global':
            return prior+fit(bank,labels,x)
        d = np.square(bank-x[:,None]).sum(2)
        j = np.arange(5)
        if method=='nearest':
            return prior+labels[j,np.argmin(d,axis=1)]
        n = min(48,d.shape[1])
        idx = np.argpartition(d,n-1,axis=1)[:,:n]
        # Local intercept at the query, penalized along with the slopes.
        return prior+fit(bank[j[:,None],idx]-x[:,None],labels[j[:,None],idx],np.zeros_like(x))


def fit(data,labels,x):
    z = np.concatenate([np.ones((*data.shape[:2],1)),data],axis=2)
    zt = z.transpose(0,2,1)
    w = np.linalg.solve(zt@z+np.eye(z.shape[2]),zt@labels[:,:,None])[:,:,0]
    return w[:,0]+(w[:,1:]*x).sum(1)


class Learner:
    def __init__(self):
        self.memory = {k:Memory() for k in ('carry','frozen','cold','wins','faults')}

    def observe(self,step,practice=False):
        for role,mem in self.memory.items():
            if role==('cold' if practice else 'frozen'):
                continue
            if role=='wins' and not step.win or role=='faults' and step.win:
                continue
            mem.observe(step)

    def predict(self,step):
        query = step.query()
        return np.stack([self.memory[k].predict(query) if k in self.memory else
                         self.memory['carry'].predict(query,k) for k in ROLES])
