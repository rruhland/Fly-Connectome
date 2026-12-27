"""CL1791. Keep the learned impact rate scale while relaxing travel alone."""
from pathlib import Path

import numpy as np

from . import early_reach as prior
from .early_reach import fit, teach

ROOT = Path('artifacts/cl1791_transit')
ROLES = ('original','usual','transit','future','both')


def movement(z, ref, cap, clock, limits, lead):
    t,_,u,v = fit.endpoints(z,ref,cap,clock)
    step,lo,hi = limits[:, :5]
    k = np.arange(47+lead)[None,:]
    start = fit.ramp(k,1.)
    turn = fit.ramp(k-t+6.,4.)
    end = fit.ramp(k-t-1.,4.)
    path = ref+(start-turn)[:,:,None]*u[:,None]+(turn-end)[:,:,None]*v[:,None]
    return np.clip(np.diff(np.clip(path,lo,hi),axis=1)/step,-.8,.8)


def solve(arm, shift, ref, cap, f, limits, lead, fast):
    class Faces:
        def pose(self,q):
            p = arm.pose(q)
            p[p[:,4]>0,3:] *= -1.
            return p

    query = f.copy()
    query[2] += lead/60.
    clock = 60*query[2]
    travel = .8*limits[0] if fast else cap

    def error(z,details=False):
        h = z.copy()
        h[:,10] = 1.5*z[:,10]-.5
        h[:,:5] *= travel/cap
        t,q,_,v = fit.endpoints(h,ref,cap,clock)
        x = fit.target(query,h)[0]
        a = arm.pose(q)
        e = fit.residual(h,Faces(),shift,ref,cap,query,limits)
        depth = prior.sink(a[:,:3]+shift,a[:,3:])
        err = np.column_stack([e,depth/.002,np.maximum(0.,.78-x[:,2])/.003,
                               np.maximum(0.,7.-t[:,0])/.03])
        if not details:
            return err
        cost = (err**2).sum(1)
        i = int(cost.argmin())
        return movement(h[i:i+1],ref,cap,clock,limits,lead)[0],dict(
            code=h[i].tolist(),target=q[i].tolist(),speed=v[i].tolist(),clock=float(t[i,0]),
            cost=float(cost[i]),radius=float(np.linalg.norm(e[i,1:4])*.037),
            exit=float(np.linalg.norm(e[i,4:7])*.37),depth=float(depth[i]),
            face=float(a[i,4]),pan=float(q[i,0]))

    z = teach.seeds(query,ref,travel)
    damping = np.full((len(z),1,1),2.)
    eye = np.eye(12)
    for _ in range(24):
        e = error(z)
        probes = (z[:,None]+.0001*eye).reshape(-1,12)
        j = (error(probes).reshape(len(z),12,-1)-e[:,None])/.0001
        step = np.linalg.solve(j@j.transpose(0,2,1)+damping*eye,j@e[:,:,None])[:,:,0]
        trial = np.clip(z-step,-1.,1.)
        better = (error(trial)**2).sum(1)<(e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better,.45,5.)[:,None,None],.001,1.e7)
    return error(z,True)
