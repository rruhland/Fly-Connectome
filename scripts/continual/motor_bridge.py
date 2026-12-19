"""CL637. Learn commands conditioned on arm history and attained future effects."""
from pathlib import Path
import numpy as np
from . import action_sense as practice, motion_attention as memory
from .action_sense import worker,digest

H = 45
N = 8


def load(files):
    files.update((Path(__file__),Path(practice.__file__),Path(memory.__file__)))
    rows = []
    for slot in range(4):
        path = practice.ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        rows.extend(d['rows'])
    assert len(rows)==len({(r['id'],r['leg']) for r in rows})==70
    return rows


def references(u,ref,limits):
    stride,lo,hi = limits
    result = [np.array(ref)]
    for cmd in u:
        result.append(np.clip(result[-1]+cmd*stride,lo,hi))
    return np.stack(result)


def history(q,u,ref,stride):
    zero = np.zeros((1,5))
    v = np.diff(q,axis=0,prepend=q[:1])/stride
    prev = np.vstack((zero,u[:-1]))
    return np.stack(((q-ref)/stride,v,prev,np.vstack((zero,prev[:-1]))),axis=1)


def examples(rows,limits):
    samples = []
    keys,values = [],[]
    for row in rows:
        for i,n in enumerate(row['steps']):
            q = np.array(row['q'][i][:n])
            u = np.array(row['u'][i][:n])
            r = references(u[:-1],row['ref'],limits)
            state = history(q,u,r,limits[0])
            samples.append((i,n,r,state,u))
            if i==5:
                k = np.array(row['key'])
                t = round(k[2]*60)
                assert 1<=t<n
                keys.append(k)
                values.append(np.vstack(((r[t]-r[0])/limits[0],state[t,:3])))
    return samples,np.stack(keys),np.stack(values)


def fit(samples,stride,blind=False):
    left = np.concatenate([np.arange(n-1,-1,-1) for _,n,*_ in samples])
    ref,s,u = [np.concatenate(v) for v in zip(*(a[2:] for a in samples))]
    moments = np.zeros((H,N+1,N+1))
    for h in range(1,H+1):
        i, = np.where(left>=h)
        end = i+h
        x = np.concatenate((((ref[end]-ref[i])/(h*stride))[:,None],s[end,:3],
                            s[i] if not blind else np.zeros_like(s[i]),u[i,None]),axis=1)
        a = x.transpose(0,2,1).reshape(-1,N+1)
        moments[h-1] = a.T@a
    return moments


def coefficients(moments):
    reg = np.diag([2.,8.,8.,8.,16.,16.,32.,32.])
    return np.stack([np.linalg.solve(m[:N,:N]+reg,m[:N,N]+reg[:,0]) for m in moments])


def effect(keys,values,query):
    dx = (keys-query)/memory.SCALE
    cost = np.sum(dx*dx,axis=1)
    idx = np.argsort(cost,kind='stable')[:32]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[7]]*.5))
    basis = np.column_stack([np.ones(len(idx)),dx[idx]])
    gram = basis.T@(w[:,None]*basis)+np.diag([0.]+[.08]*dx.shape[1])
    w *= basis@np.linalg.solve(gram,np.eye(len(gram))[0])
    v = values[idx].copy()
    v[:,1:] *= (keys[idx,2]/query[2])[:,None,None]
    return np.einsum('i,ijk->jk',w/w.sum(),v)


class Actor:
    def __init__(self,stride,coef,code,t):
        self.stride,self.coef,self.code,self.t = stride,coef,code,t
        self.last = self.older = np.zeros(5)
        self.previous = None

    def __call__(self,j,q,ref):
        if j==0:
            self.target = ref+self.stride*self.code[0]
        left = self.t-j
        if left<=-2:
            return np.zeros(5)
        h = min(H,max(1,left))
        gap = ((self.target-ref)/self.stride+(h-left)*self.code[3])/h
        v = np.zeros(5) if self.previous is None else (q-self.previous)/self.stride
        a = np.vstack((gap,self.code[1:],(q-ref)/self.stride,v,self.last,self.older))
        u = np.clip(self.coef[h-1]@a,-.8,.8)
        self.previous,self.last,self.older = q.copy(),u,self.last
        return u


class Bank:
    def __init__(self,files,limits):
        self.stride = limits[0].copy()
        samples,self.keys,self.values = examples(load(files),limits)
        self.full = coefficients(fit(samples,self.stride))
        self.blind = coefficients(fit(samples,self.stride,True))
        self.cold = coefficients(np.zeros((H,N+1,N+1)))
        self.old = coefficients(fit([a for a in samples if a[0]==7],self.stride))

    def actors(self,key):
        broken = np.roll(self.values,len(self.values)//2,axis=0)
        good,bad = [effect(self.keys,v,key) for v in (self.values,broken)]
        return [Actor(self.stride,c,v,round(key[2]*60)) for c,v in
                ((self.full,good),(self.blind,good),(self.cold,good),(self.old,good),(self.full,bad))]
