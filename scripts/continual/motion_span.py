"""CL412. Residual joint-rate covariation from successful practice."""
import numpy as np
from . import motion_attention as motor


def basis(keys,values):
    n,t,d = values.shape
    y = motor.align(values,keys[:,2],.44).reshape(n,-1)
    x = np.c_[np.ones(n),(keys-keys.mean(axis=0))/motor.SCALE]
    residual = y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    _,s,v = np.linalg.svd(residual,full_matrices=False)
    v *= np.sign(v[np.arange(len(v)),abs(v).argmax(axis=1)])[:,None]
    return (s[:6,None]*v[:6]/np.sqrt(n-1)).reshape(6,t,d)


def warp(modes,query):
    return motor.align(modes,np.full(len(modes),.44),query[2])


def shuffle(modes):
    return modes[:,np.random.default_rng(412).permutation(modes.shape[1])]


def variations(modes,q,u,successful):
    responses = [u,motor.recall(*successful,q,'small')]
    for directions in (modes,shuffle(modes)):
        for delta in warp(directions,q):
            responses.extend([u+delta,u-delta])
    return np.clip(responses,-.8,.8)
