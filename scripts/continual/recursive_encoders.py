"""CL378. Recursive encoder response shared across table and drop tasks."""
import numpy as np


def features(q,v,error,change,nonlinear):
    # All movements normalized by the same reference excursion.
    d,e,u = v/.04,error/.04,change/.04
    if not nonlinear:
        return np.stack((np.ones(5),d,e,u),axis=1)
    # The response to reference error flattens under load. Include cross-joint
    # motion and configuration so unloaded and extended positions can differ.
    gap = e+.5*u
    drive = np.tanh(gap)
    cross = np.broadcast_to(np.r_[np.sin(q),np.cos(q)],(5,10))
    return np.column_stack((np.ones(5),d,u,np.clip(e,-6,6),drive,np.tanh(.33*gap),
                np.tanh(2.*gap),d*abs(d),drive*abs(d),d*abs(drive),u*abs(drive),
                cross*.1,cross*d[:,None],cross*drive[:,None],cross*u[:,None],
                np.broadcast_to(d,(5,5))*.25,np.broadcast_to(drive,(5,5))*.25))


class Memory:
    """One rank-one update per joint when the next encoder packet arrives."""
    def __init__(self,nonlinear=True):
        self.nonlinear = nonlinear
        size = features(*np.zeros((4,5)),nonlinear).shape[1]
        self.coef = np.zeros((5,size))
        self.cov = np.tile(np.eye(size),(5,1,1))
        self.n = 0

    def step(self,q,v,ref,change,observed=None):
        x = features(q,v,ref-q,change,self.nonlinear)
        base = .4*v+.5*(ref-q)+.15*change
        pred = base+.04*np.einsum('ij,ij->i',x,self.coef)
        if observed is not None:
            p = np.einsum('ijk,ik->ij',self.cov,x)
            den = 1.+np.einsum('ij,ij->i',p,x)
            self.coef += p*((observed-pred)/(.04*den))[:,None]
            self.cov -= np.einsum('ij,ik->ijk',p,p/den[:,None])
            self.n += 1
        return np.clip(pred,-.09,.09)


def rollout(model,q,v,ref,steps):
    for change in steps:
        if model=='reference':
            delta = ref+change-q
        elif model=='follower':
            delta = np.clip(ref+change-q,-.045,.045)
        elif model=='velocity':
            delta = v
        else:
            delta = model.step(q,v,ref,change)
        q,v,ref = q+delta,delta,ref+change
    return np.stack((q,v))
