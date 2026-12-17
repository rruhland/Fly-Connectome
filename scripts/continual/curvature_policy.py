"""CL421. Compile measured movement preferences into a direct bounded policy."""
import numpy as np
from . import pair_curvature as fit,pulse_feedback as interface

ROLES = ('base','quadratic','linear','constant','shuffled','wins','mean')


def inverse(h):
    v,p = np.linalg.eigh((h+h.T)/2.)
    return (p/(np.maximum(0.,v)+.10))@p.T


class Policy:
    def __init__(self,f,motion,rates,y):
        self.model = m = fit.Model(f,motion,rates,y)
        z = motion@m.basis
        x = m.context(f)
        use = y.sum(1)>0
        goal = (z*y[:,:,None]).sum(1)[use]/y.sum(1)[use,None]
        self.w = dict(wins=fit.fit(x[use],goal),mean=goal.mean(0,keepdims=True))
        for k,w in m.weights.items():
            w = w.ravel()
            if k=='linear':
                h = np.zeros((3,3))
            else:
                h,w = w[-9:].reshape(3,3),w[:-9]
            self.w[k] = .5*w.reshape(-1,3)@inverse(h)

    def read(self,k,f):
        w = self.w[k]
        x = self.model.context(f[None])[0,:len(w)]
        z = x@w
        z *= 2./max(2.,np.linalg.norm(z))
        return (z@self.model.decode).reshape(18,5)


def act(policy,k,f,u,ref,limits):
    if k=='base':
        return u.copy()
    action = u.copy()
    action[:18] += policy.read(k,f)
    return interface.quantize(np.asarray(ref)[:5],limits,action)
