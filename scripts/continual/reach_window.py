"""CL402. Offline diagnostic using actual incoming flight, never deployed."""
import numpy as np
from scipy.optimize import least_squares
from . import drive_phase as phase
from .speed_envelope import static,check

ROLES = ('receipt','first','cue')
HORIZON = 72


def candidates(arm,shift,limits,cloud,meta,origin):
    f = np.array(meta['y'])
    seeds = static.fit(arm,shift,limits,cloud,f,dict(actual=origin,ready=origin,free=None))
    t0,t1 = 60*static.motor.path.project(f,np.array([-1.38,-1.9]))[2]
    bounds = np.r_[limits[1,:5],t0],np.r_[limits[2,:5],t1]
    result = []
    for which in ('actual','free'):
        for s in seeds[which]:
            z = np.r_[s['pose'],s['clock']]
            args = arm,shift,limits,f,s['side'],s['face'],origin
            def record(z,mode):
                # Need through-contact speed even if the geometric fit is poor.
                fit = check(z,*args,'free',True)
                revised = phase.motion(dict(y=meta['y'],fits=dict(free=fit)),'both')['fits']['free']
                result.append(dict(**revised,seed=which,mode=mode))
            record(z,'pose')
            for role in ('drive','free'):
                opt = least_squares(check,z,args=(*args,role),bounds=bounds,max_nfev=35,ftol=1.e-5)
                record(opt.x,role)
    return result


def action(target,base,start,initial,limits):
    stride,lo,hi = limits
    q = np.array(target['q'])
    v = np.array(target['v'])*np.clip(target['need']/max(1.e-10,target['speed']),0.,1.)
    ref = initial.copy()
    issued = base.copy()
    for tick in range(len(base)):
        if tick<start:
            ref = np.clip(ref+stride*base[tick],lo,hi)
        else:
            issued[tick],ref = phase.follow(q,v,target['clock']-tick,ref,limits)
    return issued


def courses(targets,meta,p,limits):
    base = np.zeros((HORIZON,5))
    t = meta['paid']
    previous = np.asarray(p['actions'][t:t+HORIZON])[:,:5]
    base[:len(previous)] = previous
    initial = np.array(p['obs'][t][3][:5])
    starts = (0,meta['first'],meta['cue'])
    return np.stack([base]+[action(target,base,start,initial,limits) for start in starts for target in targets])
