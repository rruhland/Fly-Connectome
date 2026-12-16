"""CL373. A local tool frame recovered from public movement and learned optics."""
import numpy as np
from . import public_lesson as sensor


def frame(arm,q):
    normal = arm.pose(q)[0,3:]
    jac = arm.tangent(q)
    efficiency = np.linalg.norm(jac[3:],axis=0)/(.01+np.linalg.norm(jac[:3],axis=0))
    j = int(np.argmax(efficiency))
    axis = jac[3:,j]-normal*(normal@jac[3:,j])
    if np.linalg.norm(axis)<1.e-6:
        return None,None
    axis /= np.linalg.norm(axis)
    return np.stack((normal,axis,np.cross(normal,axis))),j


def unit(angles):
    u,v = angles
    return np.array([np.cos(u)*np.cos(v),np.sin(u)*np.cos(v),np.sin(v)])


def decode(local):
    sign = 1. if local[0]>=0 else -1.
    a,b,c = sign*local
    return np.arctan2([b,c],[a,np.hypot(a,b)])


def estimate(arm,shift,history):
    v = sensor.measure(arm,shift,history)
    if v is None:
        return None
    hit = sensor.optical.observation(arm,shift,history)
    t = hit['t']
    i = int(t)
    if i+1>=len(history):
        return None
    q = np.asarray(history[i][2])+(t-i)*np.subtract(history[i+1][2],history[i][2])
    basis,j = frame(arm,q)
    if basis is None:
        return None
    for k in range(i,-1,-1):
        x = history[k][1]
        if x is not None and x[4]<-.85:
            incoming = sensor.optical.sensor.flight(x[3:],(t-k)/60)
            jump = v-incoming
            if np.linalg.norm(jump)<1.e-6:
                return None
            angles = decode(basis@jump)
            return dict(angles=angles.tolist(),axis=j,q=q.tolist(),jump=jump.tolist(),read=hit['read'])
    return None
