"""CL1823. A small timing change to the joint-level rate law, from current evidence."""
import numpy as np


SIZE = (3,8)
FEEDBACK = (1,5,6,7)


def clock(h,ratio):
    return 0 if ratio==.55 else (1 if ratio<=.71 else 2)


def design(frames,origin,read):
    phase = []
    for row in frames:
        c,o = row['choice'],row['opening']
        h = c['originalH']
        speed = o['rise']/o['ratio']
        ratio = c['ratio']
        now = read(h,speed,ratio,origin)
        ahead = read(h-1.,speed,ratio,origin)
        a = np.zeros((3,3))
        a[clock(h,ratio)] = np.clip(ahead-now,-4.,4.)
        phase.append(a)
    return np.asarray(phase).reshape(-1,3,3)


def values(x,design,w):
    a = np.repeat(x[None],len(w),axis=0)
    for j in range(3):
        q = (w[:,j,:])[:,None,None,:]*design[None,:,j,:,None]
        a[:,:,2:].reshape(len(w),len(x),3,11)[:,:,:,:8] += q
    return a


def erase(w):
    y = w.copy()
    y[...,FEEDBACK] = 0.
    return y
