"""CL2026. Continuous sensory recurrence in a direct rate readout."""
import numpy as np
from . import field_rates as rates

DIM=4+4*5+4*3


def prior():
    # A stable, unforced pair of filters. All connections are trainable.
    return np.r_[.7,.5,.4,-.7,np.eye(4,5).ravel()*.35,np.zeros(12)]


def drive(parameters,memory,gap,speed,rate,residual,dq,recursive=True):
    x=np.column_stack([(gap-.065)/.10,speed/1.4,rate.mean(1)/6.,residual.mean(1)/12.,dq.mean(1)/5.])
    x=x.clip(-1.8,1.8)
    p=parameters
    state=np.sum(p[:,4:24].reshape(-1,4,5)*x[:,None,:],axis=2)
    if recursive:
        a,b,c,d=p[:,:4].T
        old=memory
        state[:,0]+=a*old[:,0]+b*old[:,1]
        state[:,1]+=a*old[:,1]-b*old[:,0]
        state[:,2]+=c*old[:,2]+d*old[:,3]
        state[:,3]+=c*old[:,3]-d*old[:,2]
    state=np.tanh(state)
    correction=np.sum(p[:,24:].reshape(-1,3,4)*state[:,None,:],axis=2)
    return state,correction


class Readout:
    def __init__(self,parameters,n,recursive=True):
        self.params=np.broadcast_to(parameters,(n,DIM))
        if not np.isfinite(self.params).all():
            raise ValueError("invalid parameters")
        self.state=np.zeros((n,4))
        self.recursive=recursive

    def apply(self,w,ref,rate,q,dq,gap,speed,on):
        memory,correction=drive(self.params,self.state,gap,speed,rate,ref-q,dq,self.recursive)
        self.state=np.where(on[:,None],memory,self.state)
        result=w.reshape(-1,3,rates.WIDTH).copy()
        result=np.broadcast_to(result,(len(q),3,rates.WIDTH)).copy()
        result[:,:,0]+=correction
        return result.reshape(len(q),-1)
