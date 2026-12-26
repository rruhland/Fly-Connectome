"""CL1196. Retrieve earlier signed responses from three-joint motion history."""
import numpy as np
from .cross_axis import STEP


def windows(a):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(a,((3,0),(0,0))),4,axis=0)[:,:,::-1]


def keys(q,u):
    # q[t] arrived, u[t] is the command. The next reading q[t+1] is the label.
    dq = np.diff(q,axis=0,prepend=q[:1])
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    return np.concatenate([windows(dq),windows(du)],axis=-1)[:-1]


def retrieve(x,y,indices,begin=0,stop=None):
    # Evaluate in chronological order. Only outcomes preceding the query are accessible.
    predicted = np.zeros((len(indices),y.shape[1]))
    for i,j in enumerate(indices):
        end = j if stop is None else min(j,stop)
        if end<=begin:
            continue
        diff = x[begin:end]-x[j]
        dist = np.einsum('ij,ij->i',diff,diff)
        best = np.argsort(dist,kind='stable')[:3]
        weights = 1/(STEP**2+dist[best])
        predicted[i] = (weights/weights.sum())@y[begin+best]
    return predicted


def apply(x,clock,observed,linear,indices,split):
    all_axes = x.reshape(len(x),-1)
    query = np.column_stack([observed,observed-linear])
    sides = [retrieve(x[:,j],query[:,[j,j+3]],indices) for j in range(3)]
    modes = dict(neighbors=retrieve(all_axes,query,indices),
                 single=np.concatenate(sides,axis=1)[:,[0,2,4,1,3,5]],
                 commands=retrieve(x[:,:,4:].reshape(len(x),-1),query,indices),
                 clock=retrieve(clock[:,None]*STEP,query,indices),
                 fresh=retrieve(all_axes,query,indices,begin=split),
                 frozen=retrieve(all_axes,query,indices,stop=split))
    out = dict(linear=linear[indices],reverse=linear[indices]-modes['neighbors'][:,3:])
    for k,v in modes.items():
        out[k] = v[:,:3]
        name = 'residual' if k=='neighbors' else 'residual_'+k
        out[name] = linear[indices]+v[:,3:]
    return out
