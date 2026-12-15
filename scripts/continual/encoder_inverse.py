"""CL176. Identify a short pulse from ordinary encoder samples and bounded commands."""
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear

ROOT = Path('artifacts/cl176_encoder_inverse')
ROLES = ('pan','full','ideal','lead','late','one','four','twelve')
N = 6
SIZES = (1,4,12)


def probes():
    u = .20*np.eye(3*N).reshape((-1,N,3))
    return np.concatenate((np.zeros((1,N,3)),u,-u))


def apply(u,t,delta):
    seq = np.repeat(u[None],len(delta),axis=0)
    v = seq[:,t-N:t,1:4]
    v[:] = np.clip(v+delta,-.8,.8)
    return seq


def inverse(response):
    weights = np.array([100.]*3+[1.]*3)
    objective = np.r_[np.zeros(3),np.ones(3)]
    lhs = np.vstack([weights[:,None]*response.T,.5*np.eye(3*N)])
    rhs = np.r_[objective,np.zeros(3*N)]
    fit = lsq_linear(lhs,rhs,bounds=(-.40,.40),method='bvls')
    assert fit.success
    return fit.x.reshape(N,3)


def ideal(stride):
    q = np.tile(np.diag(stride),(N,1))
    v = np.zeros_like(q)
    v[-3:] = np.diag(60*stride)
    return inverse(np.c_[q,v])


class Fit:
    def __init__(self):
        self.xx = .002*np.eye(3*N)
        self.xy = np.zeros((3*N,6))

    def observe(self,commands,q):
        x = (commands-commands[0]).reshape(len(commands),-1)
        y = np.c_[q[:,1],60*(q[:,1]-q[:,0])]
        y -= y[0].copy()
        mask = np.isfinite(y).all(1)
        self.xx += x[mask].T@x[mask]
        self.xy += x[mask].T@y[mask]
        return int(mask.sum())

    def response(self):
        return np.linalg.solve(self.xx,self.xy)


def interventions(u,t,stride,learned):
    delta = np.zeros((len(ROLES),N,3))
    delta[2] = ideal(stride)
    delta[3] = np.diff(u[t-N:t+1,1:4],axis=0)
    delta[4,-2:] = 1./(60*stride)
    delta[5:] = learned
    return apply(u,t,delta)
