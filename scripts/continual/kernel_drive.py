"""CL1841. A residual in joint rates driven by changes in response estimates."""
import numpy as np

CENTERS = np.array([9.,5.,1.,-3.,-7.])
SHAPE = (len(CENTERS),3,4)


def difference(initial,other):
    d = (other[:24]-initial[:24]).reshape(3,8)
    early = d[:,:3].sum(1)/.28
    late = d[:,:5].sum(1)/.28
    return np.column_stack((early,early.mean()*np.ones(3),late,late.mean()*np.ones(3))).clip(-2.,2.)


def basis(frames):
    h = np.array([r['choice']['originalH'] for r in frames])
    z = np.exp(-.5*((h[:,None]-CENTERS)/2.2)**2)
    return z/np.maximum(z.sum(axis=1,keepdims=True),1.)


def values(x,b,context,w):
    intercepts = (w*context).sum(-1)
    updates = (b@intercepts).clip(-8.,8.)
    out = np.repeat(x[None],len(w),axis=0)
    out[:,:,2::11] += updates
    return out
