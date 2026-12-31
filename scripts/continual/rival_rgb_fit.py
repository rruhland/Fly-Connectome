"""Forecast lateral arrival from an early public RGB reading and ball history."""
import numpy as np


def basis(ball,blade,*,use_images=True,latency=2):
    """Passed prefixes end at decision, never beyond. RGB tick 0 can arrive at tick 2."""
    latest = [x for x in ball if x is not None]
    if not latest:
        return None
    x = np.array(latest[-1],dtype=float)
    # Current position, velocity and a short lateral extrapolation.
    baseline = np.array([*x,x[0]+.4*x[3],x[4]*x[3],x[1]*x[3],len(ball)/60.])
    if not use_images:
        return baseline
    seen = [(i,np.array(z)) for i,z in enumerate(blade[:max(0,len(blade)-latency)]) if z is not None]
    if not seen:
        return None
    t,a = seen[-1]
    early,b = seen[-min(len(seen),4)]
    velocity = (a-b)/max(1,t-early)
    avg = np.mean([row for _,row in seen[-3:]],axis=0)
    # Track both visible rim angle and movement, treating them as image measurements.
    return np.r_[baseline,(a[0]-320)*.004,a[1]*.004,a[2:6],velocity[:3],
                 avg[2],avg[2]*x[4],avg[2]*x[1],(avg[0]-320)*avg[2],(avg[1]-240)*avg[2]]


def fit(x,y,reg=18.):
    x,y = np.asarray(x),np.asarray(y)
    center = x.mean(0)
    scale = x.std(0).clip(1.e-5)
    f = np.clip((x-center)/scale,-3.5,3.5)
    target = y.mean(0)
    w = np.linalg.solve(f.T@f+reg*np.eye(x.shape[1]),f.T@(y-target))
    return center,scale,w,target


def predict(model,x):
    center,scale,w,target = model
    return target+np.clip((x-center)/scale,-3.5,3.5)@w
