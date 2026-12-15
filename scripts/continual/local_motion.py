"""CL211. Interpolate directly among measured public encoder transitions."""
import numpy as np
from scipy.spatial import cKDTree
from .motion_steps import SCALE


def state(prev,q,before,ref,goal,j):
    velocity = (q-prev)/SCALE
    last = (ref-before)/SCALE
    step = (goal-ref)/SCALE
    error = (ref-q)/SCALE
    gap = error+.5*(step-velocity)
    v,c,a,h,g = (x[:,j] for x in (velocity,step,last,error,gap))
    # Distinguish coasting, driving and reversal while pooling large lags.
    key = np.c_[v,.5*c,.3*a,np.tanh(h),np.tanh(g),np.tanh(g-.5*v),.25*np.tanh(h/3)]
    effort = np.tanh(gap-.5*velocity)
    shared = np.delete(np.stack([velocity,effort],axis=2),j,axis=1).reshape(len(q),-1)
    neighbors = np.c_[key,.12*shared,.15*q[:,1:4]]
    features = np.c_[np.ones(len(v)),key,np.clip(h,-2.,2.),np.tanh(h+c-v),np.tanh(2*g),
                     np.tanh(.5*g),.3*shared,.3*q[:,1:4]]
    return neighbors,features


class Memory:
    def __init__(self,mode):
        self.mode = mode
        self.samples = []
        self.fit = None

    def update(self,q,r):
        values = [v.reshape(-1,5) for v in (q[...,:-2,:],q[...,1:-1,:],r[...,:-2,:],r[...,1:-1,:],
                                           r[...,2:,:],q[...,2:,:])]
        data = np.concatenate(values,axis=1)
        self.samples.append(data[np.isfinite(data).all(1)])
        self.fit = None

    def build(self):
        pieces = np.split(np.concatenate(self.samples),6,axis=1)
        self.fit = []
        for j in range(5):
            neighbors,x = state(*pieces[:5],j)
            y = (pieces[-1][:,j]-pieces[1][:,j])/SCALE
            reg = .04*np.eye(x.shape[1])
            reg[0,0] = .001
            coef = np.linalg.solve(x.T@x+reg,x.T@y)
            self.fit.append((cKDTree(neighbors),x,y,reg,coef))

    def step(self,prev,q,before,ref,goal):
        if self.fit is None:
            self.build()
        result = []
        for j,(tree,x,y,reg,coef) in enumerate(self.fit):
            key,z = state(prev,q,before,ref,goal,j)
            if self.mode=='global':
                result.append(z@coef)
            elif self.mode=='nearest':
                result.append(y[tree.query(key)[1]])
            else:
                dist,index = tree.query(key,k=np.arange(1,min(64,len(y))+1))
                weight = np.exp(-2*(dist/np.maximum(.05,dist[:,-1:]))**2)
                rows = x[index]
                weighted = (rows*weight[:,:,None]).transpose(0,2,1)
                beta = np.linalg.solve(weighted@rows+reg,weighted@y[index][:,:,None])
                result.append((z*beta[:,:,0]).sum(1))
        return q+np.clip(SCALE*np.column_stack(result),-.08,.08)
