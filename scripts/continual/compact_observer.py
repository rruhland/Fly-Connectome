"""CL1718. Batch the CL1717 observers and store shared receipts just once."""
from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .nonlinear_recall import gate, initial, servo
from .servo_state import LIMIT, STEP

ROOT = Path('artifacts/cl1718_compact_observer')
LOCK = '5bc3172b41049c9f27ee8cca5b7d5af8d6e819f9feb9be4539d95c8ba966ca40'


@contextmanager
def kernel():
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/'neighbors.so'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(target)],check=True)
        select = ct.CDLL(str(target)).nearest
        def ptr(dtype,ndim):
            return np.ctypeslib.ndpointer(dtype=dtype,ndim=ndim,flags='C_CONTIGUOUS')
        select.argtypes = [ct.c_int]*3+[ptr(np.int32,1),ptr(np.float64,2),ptr(np.int32,3)]
        select.restype = None
        yield select


class Compact:
    def __init__(self,prior,select):
        self.select = select
        self.prior = initial(prior)
        body = servo.Body(prior)
        self.empty = (self.prior,body.linear.w,body.response.w,body.linear.P,body.response.P,
                      body.loss,body.rows,body.states)
        self.states = {}
        self.fresh = 0
        # Eight old histories plus the new receipts, irrespective of duration.
        self.rows = np.empty(((gate.MAX+1)*LIMIT,3,13))
        self.local = np.empty(((gate.MAX+1)*LIMIT,3,4))

    def reset(self):
        self.keys = list(self.states)+[self.fresh]
        self.n = len(self.keys)
        probs = np.ones(self.n)
        if self.n>1:
            probs *= .1/(self.n-1)
            probs[-2] = .9
        route,w,v,P,Q,loss,rows,states = zip(*self.states.values(),self.empty)
        self.route = gate.Scratch(route,probs)
        self.w = np.stack(w+v)
        self.P = np.stack(P+Q)
        self.loss = np.stack(loss)
        self.ends = np.zeros(self.n+1,np.int32)
        size = 0
        for i,(rr,ss) in enumerate(zip(rows,states)):
            end = size+len(rr)
            self.rows[size:end] = rr
            self.local[size:end] = ss
            size = end
            self.ends[i+1] = size
        self.offset,self.recent = size,0
        self.ids = np.empty((self.n,5,7),np.int32)
        self.u,self.q = np.zeros(3),None
        self.d,self.taps = np.zeros((3,4)),np.zeros((3,8))
        self.x = np.zeros((3,60))

    def observe(self,y):
        self.route.observe(y)
        if self.recent==LIMIT:
            for a in (self.rows,self.local):
                a[self.offset:self.offset+LIMIT-1] = a[self.offset+1:self.offset+LIMIT].copy()
            self.recent -= 1
        end = self.offset+self.recent
        self.rows[end,:,:4] = self.d
        self.rows[end,:,4:12] = self.taps
        self.rows[end,:,12] = y
        self.local[end] = self.state
        self.recent += 1
        self.loss *= .97
        self.loss += np.minimum(5.,abs(y-self.previous)/STEP)
        # Linear rows have zero autoregressive weights and covariance.
        if self.x.any():
            gain = self.P@self.x.T
            gain = np.linalg.solve(np.eye(3)+self.x@gain,gain.transpose(0,2,1)).transpose(0,2,1)
            self.w += (gain@(y-self.pred)[...,None])[...,0]
            self.P -= gain@(self.x@self.P)
        self.d[:,1:] = self.d[:,:-1].copy()
        self.d[:,0] = y

    def neighbors(self,options,end):
        rows = self.rows[:end]
        diff = (rows[:,:,:8]-np.column_stack([self.d,self.taps[:,:4]])).reshape(end,24)
        dist = np.einsum('ij,ij->i',diff,diff)
        local = (((self.local[:end]-self.state)/STEP)**2).sum(axis=2)
        costs = np.column_stack([dist,local+.25*local.sum(axis=1,keepdims=True),local])
        self.select(self.n,self.recent,LIMIT,self.ends,costs,self.ids)
        # Retain the original reduction order including for short histories.
        for j,top in enumerate(self.ids[:,:3,0]):
            if top[0]<0:
                continue
            ix = top[top>=0]
            w = 1/(STEP**2+dist[ix])
            residual = rows[ix,:,12]-np.einsum('naj,aj->na',rows[ix,:,4:12],self.w[j,:24].reshape(3,8))
            options[j,2] += (w/w.sum())@residual
        axes = np.arange(3)
        for k,c in [(3,1),(4,4)]:
            idx = self.ids[:,:,c:c+3]
            valid = idx>=0
            idx = np.maximum(idx,0)
            w = valid/(1+costs[idx,c+axes])
            den = w.sum(axis=1)
            np.divide((w*rows[idx,axes,12]).sum(axis=1),den,out=options[:,k],where=den>0)

    def tick(self,u,q):
        u,q = np.asarray(u,float),np.asarray(q,float)
        if u.shape!=(3,) or q.shape!=(3,) or not np.isfinite([u,q]).all():
            raise ValueError('Need three measured and three requested angles')
        if self.q is not None:
            self.observe(q-self.q)
        du = u-self.u
        linear = self.route.predict(du)
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = du
        self.u,self.q = u.copy(),q.copy()
        for j in range(3):
            self.x[j,j*8:j*8+8] = self.taps[j]
            self.x[j,24+j*12:36+j*12] = self.d.ravel()
        self.pred = (self.x@self.w[...,None])[...,0]
        self.state = np.column_stack([u-self.taps[:,0]-q,self.d[:,0],self.d[:,1],self.taps[:,0]])
        options = np.repeat(self.pred[:self.n,None,:],5,axis=1)
        options[:,1] = self.pred[self.n:]
        if self.offset+self.recent:
            self.neighbors(options,self.offset+self.recent)
        self.previous = options
        p = np.exp(-(self.loss-self.loss.min(axis=1,keepdims=True))*.25)
        p /= p.sum(axis=1,keepdims=True)
        return dict(adaptive=gate.weights(self.route.logs)@((p*options).sum(axis=1)),routed_linear=linear)

    def finish(self):
        j = int(np.argmax(self.route.logs))
        key = self.keys[j]
        self.states.pop(key,None)
        if key==self.fresh:
            self.fresh += 1
        start,end = self.ends[j:j+2]
        start = max(start,end+self.recent-LIMIT)
        def keep(a):
            return np.concatenate([a[start:end],a[self.offset:self.offset+self.recent]])
        self.states[key] = (self.route.state(j),self.w[j].copy(),self.w[j+self.n].copy(),
                            self.P[j].copy(),self.P[j+self.n].copy(),self.loss[j].copy(),
                            keep(self.rows),keep(self.local))
        if len(self.states)>gate.MAX:
            del self.states[next(iter(self.states))]
        return dict(keys=self.keys,selected=key,weights=gate.weights(self.route.logs).tolist())
