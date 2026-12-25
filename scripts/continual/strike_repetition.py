"""CL1110. Rehearse a strike using joint tracking errors from the previous try."""
from pathlib import Path
import numpy as np

from . import early_reach as reach,track_teacher as teacher

ROOT = Path('artifacts/cl1110_strike_repetition')


def plan(arm,shift,ref,cap,f,limits):
    # The 3-cycle ramp in teacher.tapes consumes one cycle more than CL907.
    clock = 60*f[2]
    fit = reach.fit
    cue = f.copy()
    cue[2] -= 1/60
    class Faces:
        def pose(self,q):
            p = arm.pose(q)
            p[p[:,4]>0,3:] *= -1.
            return p
    def error(z):
        h = z.copy()
        h[:,10] = 1.5*z[:,10]-.5
        t,q,_,v = fit.endpoints(h,ref,cap,clock-1.)
        pos = fit.target(cue,h)[0]
        pose = arm.pose(q)
        sink = reach.sink(pose[:,:3]+shift,pose[:,3:])
        e = fit.residual(h,Faces(),shift,ref,cap,cue,limits)
        return np.column_stack([e,sink/.002,np.maximum(0.,.78-pos[:,2])/.003,
                                np.maximum(0.,7.-t[:,0])/.03])
    z = reach.teach.seeds(cue,ref,cap)
    damping = np.full((len(z),1,1),2.)
    eye = np.eye(12)
    for _ in range(24):
        e = error(z)
        probes = (z[:,None]+.0001*eye).reshape(-1,12)
        j = (error(probes).reshape(len(z),12,-1)-e[:,None])/.0001
        step = np.linalg.solve(j@j.transpose(0,2,1)+damping*eye,j@e[:,:,None])[:,:,0]
        trial = np.clip(z-step,-1.,1.)
        better = np.square(error(trial)).sum(1)<np.square(e).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better,.45,5.)[:,None,None],.001,1.e7)
    cost = np.square(error(z)).sum(1)
    z[:,10] = 1.5*z[:,10]-.5
    t,q,_,v = fit.endpoints(z,ref,cap,clock-1.)
    return np.column_stack([q-ref,v,t+1.]),cost


def revise(reference,attempt,trace,ref,limits,rotated):
    # Infer the last position error and average velocity error over three
    # controls. Track the intended movement, never the corrected reference.
    step,lo,hi = limits[:,:5]
    updated = attempt.copy()
    errors = []
    for i,t in enumerate(reference[:,-1].astype(int)):
        q = trace[i,t-3:t+1,6:11]
        if not np.isfinite(q).all():
            errors.append(None)
            continue
        delta = reference[i,:5]
        v = reference[i,5:10]
        duration = reference[i,10]
        u = (delta-4*v)/(duration-5.5)
        k = np.arange(t-3,t+1)
        b = teacher.pace.ramp(k-duration+6.,4.)
        target = np.clip(ref+(k-1.5-b)[:,None]*u+b[:,None]*v,lo,hi)
        e = target-q
        errors.append(e[-1].tolist())
        d = np.r_[e[-1],(e[-1]-e[0])/3.]
        if rotated:
            d = np.roll(d.reshape(2,5),1,axis=1).ravel()
        updated[i,:10] += .8*np.clip(d,-np.repeat([.10,.017],5),np.repeat([.10,.017],5))
        updated[i,:5] = np.clip(ref+updated[i,:5],lo,hi)-ref
        updated[i,5:10] = np.clip(updated[i,5:10],-.8*step,.8*step)
    return updated,errors
