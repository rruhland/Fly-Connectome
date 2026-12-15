"""CL205. One bounded feedback response on an already-issued movement."""
import numpy as np
from . import motion_steps as skill


def schedule(f):
    return int(np.clip(np.rint(6+60*f[2])-8,6,16))


def adjust(model,arm,shift,f,angles,ref):
    j = schedule(f)
    assert angles.shape==(2,5) and ref.shape==(14,5)
    future = skill.rollout(model,angles[:1],angles[1:],ref[None])[0]
    path = np.vstack((angles[1:],future))
    ticks = np.arange(0.,12.,.25)
    lo = ticks.astype(int)
    q = path[lo]+(ticks-lo)[:,None]*(path[lo+1]-path[lo])
    t = (j+ticks-6)/60-f[2]
    x,z,_,vx,vy,vz = f
    ball = np.column_stack((x+t*vx,-1.53+t*vy,z+t*vz-4.905*t*t))
    pose = arm.pose(q)
    diff = ball-pose[:,:3]-shift
    k = np.linalg.norm(diff,axis=1).argmin()
    n = pose[k,3:]
    transverse = diff[k]-(diff[k]@n)*n
    gap = np.linalg.norm(transverse)
    goal = transverse*np.clip(gap-.045,0.,.030)/max(gap,1.e-10)
    # Differential of acquired kinematics, regularized for small arm changes.
    jacobian = arm.tangent(q[k])
    mat = np.vstack((jacobian[:3],.15*jacobian[3:],.05*np.eye(5)))
    delta = np.linalg.lstsq(mat,np.r_[goal,np.zeros(8)],rcond=None)[0]
    return delta/max(1.,np.max(abs(delta))/.12),np.r_[gap,ticks[k],goal]


def apply(u,j,ref,delta,limits):
    if not np.any(delta):
        return u.copy()
    stride,lo,hi = limits[:,:5]
    commands = u.copy()
    current = ref[j].copy()
    for k in range(j,len(u)):
        desired = np.clip(ref[k+1]+min(1.,(k-j+1)/3.)*delta,lo,hi)
        commands[k] = np.clip((desired-current)/stride,-.8,.8)
        current = np.clip(current+commands[k]*stride,lo,hi)
    return commands
