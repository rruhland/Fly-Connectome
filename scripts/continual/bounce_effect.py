"""Direct prediction of the consequence of a finite joint-command sequence."""
import numpy as np


def features(q, ref, actions, limits):
    """Return per-axis basis and uncluttered reference-change baseline."""
    stride,low,high = limits
    original = np.broadcast_to(q,actions[:,0].shape)
    target = np.broadcast_to(ref,original.shape).copy()
    fast = slow = original
    # Two response time scales and a finite-slew hypothesis. Only commands,
    # public limits and initial measurements are required to evaluate them.
    for u in actions.transpose(1,0,2):
        target = np.clip(target+stride*u,low,high)
        fast = fast+np.clip(.6*(target-fast),-.035,.035)
        slow = slow+np.clip(.35*(target-slow),-.026,.026)
    motion = target-original
    basis = np.stack([motion,fast-original,slow-original,
                      target-fast,stride*actions[:,0],stride*actions[:,-1],
                      np.minimum(0,motion),np.abs(slow-original)],axis=-1)
    return np.concatenate((basis/.10,np.tanh(basis/.03)),axis=-1), motion


class Consequence:
    def __init__(self, prior=None):
        self.gram = np.tile(.15*np.eye(16),(5,1,1))
        self.rhs = np.zeros((5,16))
        if prior is not None:
            self.rhs = .15*prior.copy()
        self.n = 0

    def learn(self, x, y):
        self.gram += np.einsum("nji,njk->jik",x,x)
        self.rhs += np.einsum("nji,nj->ji",x,y)
        self.n += len(x)

    def weights(self):
        return np.linalg.solve(self.gram,self.rhs[...,None])[...,0]

    def predict(self, x):
        return np.einsum("nji,ji->nj",x,self.weights())
