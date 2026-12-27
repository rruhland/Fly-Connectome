"""CL1840. Store the preparation evidence next to what later motion taught."""
import numpy as np

from . import arm_kernel as model


def response(state):
    return state[:24].reshape(3,8)[:,:3].sum(1)


def weights(state,bank):
    key = response(state)
    if not np.isfinite(key).all():
        raise ValueError('Nonfinite preparation response')
    s = np.array([0. if lesson is None else np.exp(-.5*np.sum(((k-key)/.1)**2))
                  for k,lesson in bank],dtype=float)
    return s/(.08+s.sum())


def record(state,movement):
    return response(state),model.lesson(movement,state)


def recall(initial,bank,role='association',other=()):
    a = [v for _,v in bank]
    w = weights(initial,bank)
    if role in ('recent','pooled'):
        idx = [j for j,v in enumerate(a) if v is not None]
        w[:] = 0
        if idx:
            use = idx[-1:] if role=='recent' else idx
            w[use] = 1./len(use)
    elif role in ('foreign','swap'):
        a = [v for _,v in other]
        if role=='foreign':
            w = weights(initial,other)
    elif role=='ready':
        w[:] = 0
    elif role!='association':
        raise ValueError(role)
    return model.combine(initial,a,w),w
