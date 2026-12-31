"""CL1956. Recurrent direct rates for pitch joints. Only public measurements."""
import numpy as np

WIDTH = 12
DIM = 3*WIDTH


def basis(ref, rate, q, change, gap, speed):
    """(batch,3) pitch counts and (batch,) public side estimates in m and m/s."""
    z = np.clip((gap-.065)/.10,-1.,1.5)
    v = np.clip(speed/1.4,-1.5,1.5)
    screen = np.stack([np.ones_like(z),z,v,np.abs(v),np.maximum(z,0.)*v],axis=1)
    a = (ref,rate,ref-q,change)
    scale = (18.,5.,10.,5.)
    common = np.stack([x.mean(axis=1)/s for x,s in zip(a,scale)],axis=1)
    own = np.stack([(x-x.mean(axis=1,keepdims=True))/s for x,s in zip(a[:3],scale)],axis=2)
    state = np.concatenate((screen,common),axis=1)
    return np.concatenate((np.broadcast_to(state[:,None,:],(*own.shape[:2],9)),own),axis=2)


def bound(want, ref, rate):
    """Reserve braking distance for the next read at the simulated limits."""
    # Integer stopping distance after this step is max(0, |v|-4).
    def room(left):
        return np.minimum(left, np.floor((left+4)/2))
    low = np.maximum(np.maximum(-8.,rate-4.),-room(34.+ref))
    high = np.minimum(np.minimum(8.,rate+4.),room(34.-ref))
    return np.clip(np.rint(want),low,high)


def rates(weights,ref,rate,q,change,gap,speed):
    x = basis(ref,rate,q,change,gap,speed)
    raw = np.sum(weights.reshape(-1,3,WIDTH)*x,axis=-1)
    return bound(raw,ref,rate)
