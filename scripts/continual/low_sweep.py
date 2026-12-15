"""CL162. Use flex and shoulder pan near the low limit while stabilizing roll."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl162_low_sweep')
ROLES = ('coupled','constant','slow','static')


def use(f,gap):
    return abs(f[0])>=.20 and gap[1]<-.096


def roll(p,w,side):
    return -.737+np.arctan(np.tan(p)*np.sin(w-3.435))-.04*side


def target(f,role,limits):
    x = f[0]+.0055
    side = 1 if x>=0 else -1
    size = np.clip(.84+3.25*(abs(x)-.28),.72,1.12)
    p = -side*size
    w = .92-.34*(size-.85)
    q = np.array([p,*limits[1,1:3],w,roll(p,w,side)])
    v = np.array([-.048*side,0.,0.,.043,0.])
    if role=='slow':
        v = np.array([-.020*side,.031,.022,.015,0.])
    if role=='static':
        v[:] = 0.
    return q,v,60*f[2]+2.25-3*(size-.84)


def pose(q,v,phase,role):
    z = q+v*phase
    if role=='coupled':
        z[4] = roll(z[0],z[3],-np.sign(q[0]))
    return z


if __name__=='__main__':
    import sys
    from . import drive_trials
    drive_trials.batch(sys.modules[__name__])
