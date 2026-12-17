"""CL397. Retrieve previous movements through compatibility of their effects."""
import numpy as np
from . import axis_evidence as axis

ROLES = ('empty','current','carry','address','uniform','nearest','label','exact')


def posterior(prior,evidence):
    logp = np.log(prior)+evidence
    p = np.exp(logp-logp.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


def retrieve(history,lesson,role):
    p = posterior(axis.PRIOR,lesson)
    if not history:
        return axis.matrix(axis.update(axis.PRIOR,lesson)),[1.]
    old = posterior(axis.PRIOR,np.stack(history))
    # Marginal likelihood ratio of one shared source vs independent
    # sources for two movements, assuming independence across outputs.
    w = np.prod((old*p/axis.PRIOR).sum(-1),axis=1)
    w = np.r_[1.,w]
    if role=='uniform':
        w.fill(1.)
    elif role=='nearest':
        w = (np.arange(len(w))==w.argmax()).astype(float)
    elif role!='address':
        raise ValueError(role)
    w /= w.sum()
    joint = posterior(np.maximum(old,1.e-300),lesson)
    pooled = np.einsum('i,ijk->jk',w,np.concatenate([p[None],joint]))
    return axis.matrix(.98*pooled+.02*axis.PRIOR),w.tolist()


def issue(limits,initial,commands,mapping):
    if np.array_equal(mapping,axis.I):
        return commands.copy()
    inverse = np.linalg.inv(mapping)
    estimated = desired = initial
    stride,lo,hi = limits[:,:5]
    sent = np.empty_like(commands)
    for i,cmd in enumerate(commands):
        desired = np.clip(desired+stride*cmd,lo,hi)
        u = cmd if i<axis.CUT else np.clip(inverse@((desired-estimated)/stride),-.8,.8)
        estimated = np.clip(estimated+stride*np.clip(mapping@u,-.8,.8),lo,hi)
        sent[i] = u
    return sent
