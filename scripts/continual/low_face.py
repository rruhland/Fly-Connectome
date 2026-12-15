"""CL093. Local constrained reach on native post-bounce paths, diagnostics only."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from . import switched_access_score as source
from .switched_access_score import a,_read,_write,digest

ROOT = Path('artifacts/cl093_low_face')
PLAN = ROOT/'PROTOCOL.md'
CAP = np.array([4.,2.,2.,4.,4.])
BANDS = ('geometry','interior','full')


def evaluate(arm,path,initial,limits,z):
    q,t,speed = z[:5],z[5],z[6]
    j = np.clip(np.searchsorted(path[:,0],t),1,len(path)-1)
    lo,hi = path[j-1],path[j]
    state = lo+(hi-lo)*((t-lo[0])/(hi[0]-lo[0]))
    x,v = state[1:4],state[4:7]
    h = np.eye(5)*1.e-5
    pose = arm.pose(np.vstack((q,q+h,q-h)))
    c,n = pose[0,:3],pose[0,3:].copy()
    side = np.sign(n[1])
    n *= side
    jac = (pose[1:6]-pose[6:])/(2.e-5)
    g = x-c
    lever = jac[:,:3]@n-side*jac[:,3:]@g
    lower,upper = limits[1:,:5]
    capacity = np.minimum(CAP,60*np.where(lever>0,q-lower,upper-q))
    maximum = np.abs(lever)@capacity
    out = v+1.935*(speed-v@n)*n+[0.,.25,-.27]
    dt = (out[2]+np.sqrt(max(0.,out[2]**2+19.62*(x[2]-.78))))/9.81
    land = x[:2]+out[:2]*dt/(1+.09*dt*np.linalg.norm(out))
    net = -x[1]/max(.01,out[1]-.1)
    znet = x[2]+net*(out[2]-4.905*net)
    radius = np.linalg.norm(np.cross(g,n))
    margins = np.r_[5.2*t-np.abs(q-initial),-v@n-.45,n[1]-.01,
                    maximum-speed,out[1]-.1,land[1],-land[1],-abs(land[0]),znet]
    return np.r_[t,x,v,q,c,n,radius,speed,maximum],g@n-.026,margins,lever,capacity


def constraint(mode):
    if mode=='geometry':
        return np.zeros(7)
    return np.r_[np.zeros(9),[.12,-1.23,-.64,.96] if mode=='interior' else [0.,-1.37,-.7625,.9325]]


def solve(arm,path,initial,limits,original,mode):
    @lru_cache(maxsize=128)
    def compute(v):
        return evaluate(arm,path,initial,limits,np.asarray(v))
    required = constraint(mode)
    bounds = list(zip(limits[1,:5],limits[2,:5]))+[(max(.05,path[0,0]),min(32/60,path[-1,0])),(.25,2.10)]
    if bounds[5][0]>=bounds[5][1]:
        return []
    def eq(z):
        return compute(tuple(z))[1]
    def feasible(z):
        return compute(tuple(z))[2][:len(required)]-required
    def objective(z):
        return 100*compute(tuple(z))[0][18]**2
    candidates = []
    for offset in (0.,.010):
        seed = np.r_[original[10:15],original[0]+offset,.75]
        fit = minimize(objective,seed,method='SLSQP',bounds=bounds,
             constraints=[dict(type='eq',fun=eq),dict(type='ineq',fun=feasible)],
             options=dict(maxiter=65,ftol=1.e-9))
        z = fit.x
        if abs(eq(z))>1.e-6 or np.min(feasible(z))< -1.e-6:
            continue
        if not any(np.max(abs(z-previous))<1.e-4 for previous in candidates):
            candidates.append(z)
    return [compute(tuple(z)) for z in sorted(candidates,key=objective)]


def actions(arm,limits,ref,option):
    target,_,_,lever,capacity = option
    norm = np.maximum(1.e-12,abs(lever)@capacity)
    rates = [a.T.drive(arm,target),np.sign(lever)*capacity*min(1.,(target[19]+.1)/norm)/60.]
    return np.vstack([a.T.motion(ref,limits,target[7:12],target[0]*60+offset,r,np.zeros((1,5)))
                      for r in rates for offset in (-1.,0.,1.)])


def cases(raw):
    old = np.flatnonzero(raw['original'])
    return {tuple(raw['index'][j]):(n,j) for n,j in enumerate(old)
            if raw['depth'][j]<1.10 and raw['forecast'][j,1]<=1.04}
