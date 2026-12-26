"""Choose a response seed using completed public setup reads only."""
from itertools import permutations

import numpy as np

from .opening_replay import trajectory

BASIC = ('reference','mean','wrong')


def choices(table,personal):
    kernels = np.asarray(personal,dtype=float).reshape(3,8)
    result = dict(reference=np.asarray(table,dtype=float).reshape(3,8))
    for order in permutations(range(3)):
        tag = {(0,1,2):'mean',(1,2,0):'wrong'}.get(order,''.join(map(str,order)))
        result[tag] = kernels[list(order)]
    if not np.isfinite(list(result.values())).all():
        raise ValueError('Invalid response')
    return result


def errors(u,q,weights):
    u,q = np.asarray(u,float),np.asarray(q,float)
    if u.ndim!=2 or u.shape[1]!=3 or u.shape!=q.shape or len(u)<4 or not np.isfinite([u,q]).all():
        raise ValueError('Expected at least four aligned command and encoder triples')
    # u[i] is issued after q[i]. The last request has no measured effect yet.
    pred = np.vstack((np.zeros(3),trajectory(u[:-1],weights)))
    residual = q-pred
    return np.abs(residual[3:]-residual[:-3])


def evaluate(u,q,bank):
    loss = {k:float(errors(u,q,w).mean()) for k,w in bank.items()}
    return dict(loss=loss,selected=min(BASIC,key=loss.get),reverse=max(BASIC,key=loss.get),
                expanded=min(loss,key=loss.get))
