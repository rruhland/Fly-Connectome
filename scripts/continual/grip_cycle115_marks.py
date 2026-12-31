"""Offline comparison of side-camera elevation with measured pitch. No simulator."""
import numpy as np

PITCH = np.array([-4.935510,-5.402941,-4.153562])  # local tangent in mm/deg, CL1307
AGE = np.arange(15.,81.,5.)*.001
SCALE = np.arange(16,25)*.05
SHUTTER = np.linspace(-.013,.013,5)
NAMES=("rigid","desk","high","mild","strong")
FREQUENCY=np.array([19.590118237217073,18.84955592153876,23.876104167282428])
DECAY=np.array([4.82564550784612,1.8944516501989659,1.6754371534990524])
SHARE=np.array([0.,.33,.93,.67,.93])


def loss(clock,q,stamp,y):
    """Per hypothesis, camera age and scale. Inputs stop at current read."""
    t=np.asarray(clock,float)
    z=(np.asarray(q,float)-q[0])*(180/np.pi)@PITCH
    stamp=np.asarray(stamp,float)
    y=np.asarray(y,float)
    if (t.ndim!=1 or len(t)<2 or z.shape!=t.shape or np.any(np.diff(t)<=0)
            or stamp.ndim!=1 or y.shape!=stamp.shape or
            not all(np.isfinite(a).all() for a in (t,z,stamp,y))):
        raise ValueError("invalid measurement")
    exposure=stamp[:,None,None]-AGE[None,:,None]+SHUTTER[None,None,:]
    if np.any(exposure<t[0]) or np.any(exposure>t[-1]):
        raise ValueError("unbracketed exposures")
    if len(stamp)<8 or np.ptp(z)<5:
        return None
    v=np.diff(z)/np.diff(t)
    dv=np.diff(v,prepend=0.)
    dt=np.maximum(0.,exposure[...,None]-t[:-1])
    rigid=np.interp(exposure,t,z)
    shift=np.stack([((np.exp(-d*dt)*np.sin(w*dt))@dv)/w
                    for w,d in zip(FREQUENCY,DECAY,strict=True)])
    visible=rigid-SHARE[:,None,None,None]*shift[[0,0,0,1,2]]
    expected=visible.mean(axis=-1)[:,:,:,None]*SCALE
    return abs(expected-y[None,:,None,None]).mean(axis=1)


def read(log,noise=None):
    """CL2111 public observations. Activation gates the time interval only."""
    clock=[]
    q=[]
    stamp=[]
    y=[]
    for t,joints,_,blade,frames,enabled,*rest in log:
        if not clock and not enabled:
            continue
        if clock and t>clock[0]+.65:
            break
        q.append(joints[1:4])
        clock.append(t)
        for frame in frames:
            if frame["face"] is None or blade is None:
                continue
            s=frame["stamp"]
            if s>t or frame["processed"]>t:
                raise ValueError("future frame")
            elevation=(blade[1]-frame["face"][1])*76./blade[2]
            if noise is not None:
                s+=noise.uniform(-.006,.006)
                elevation+=noise.normal(0.,.65)
            if clock[0]+.093<=s<=t:
                stamp.append(s)
                y.append(elevation)
    return None if len(clock)<2 else loss(clock,q,stamp,y)


def decide(estimates,names=NAMES):
    usable=[e for e in estimates if e is not None]
    if not usable:
        return dict(n=0,choice=None,nearest=None)
    errors=np.mean(usable,axis=0).min(axis=(1,2))
    values={name:float(errors[NAMES.index(name)]) for name in names}
    first,second,*_=sorted(names,key=lambda s:values[s])
    margin=values[second]-values[first]
    return dict(n=len(usable),costs=values,margin=margin,nearest=first,
                choice=first if values[first]<=2. and margin>=.5 else None)
