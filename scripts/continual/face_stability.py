"""CL1681. Relabel a fixed direct movement bank under a fitted response."""
from pathlib import Path

import numpy as np

from .free_intercept import ramp

ROOT = Path('artifacts/cl1681_face_stability')
LOCK = '0c3130623b3a14916ff6384d9d685654103b3ccdf4749be9f6861eeb45ed4ad6'
SCALE = np.r_[np.full(5,.02),np.full(5,.004)]
EPS = 1.e-4


def fit_response(games):
    """CL1501 normal equations, kept here to avoid the simulator trial imports."""
    gram = .001*np.tile(np.eye(8),(5,1,1))
    cross = np.zeros((5,8))
    n = 0
    for g in games:
        for p in g['points']:
            q,ref = np.array([o[2:] for o in p['obs']]).transpose(1,0,2)
            x = np.lib.stride_tricks.sliding_window_view(np.diff(ref,axis=0),8,axis=0)[:,:,::-1]
            gram += np.einsum('tai,taj->aij',x,x)
            cross += np.einsum('tai,ta->ai',x,np.diff(q,axis=0)[7:])
            n += len(x)
    return np.linalg.solve(gram,cross[:,:,None])[:,:,0], n


def decode(c,clock,ref,limits):
    """Vectorized CL908 decode. Log the unconstrained position excursions too."""
    t = np.maximum(7.,clock+c[:,10])
    stride,low,high = limits
    v = c[:,5:10]
    u = (c[:,:5]-4.*v)/(t[:,None]-4.5)
    k = np.arange(47)
    mix = ramp(k-t[:,None]+6.,4.)
    raw = (ref[:,None]+(ramp(k,1.)-mix)[:,:,None]*u[:,None]
           +(mix-ramp(k-t[:,None]-1.,4.))[:,:,None]*v[:,None])
    path = np.clip(raw,low,high)
    rate = np.clip(np.diff(path,axis=1)/stride,-.8,.8)
    return t,rate,np.max(abs(raw-path),axis=(1,2))


def samples(rate,ref,t,limits,kernel):
    """Filter actual bounded reference changes, then interpolate the modeled angles."""
    stride,low,high = limits
    last = ref
    change = np.zeros((len(t),max(46,int(np.ceil(max(t)))+2),5))
    for j in range(rate.shape[1]):
        now = np.clip(last+stride*rate[:,j],low,high)
        change[:,j] = now-last
        last = now
    velocity = change*kernel[:,0]
    for j in range(1,kernel.shape[1]):
        velocity[:,j:] += change[:,:-j]*kernel[:,j]
    q = ref[:,None]+np.pad(np.cumsum(velocity,axis=1),((0,0),(1,0),(0,0)))
    stamp = t[:,None]+np.arange(-2,3)
    at = np.floor(stamp).astype(int)
    idx = np.arange(len(t))[:,None]
    return q[idx,at]+(stamp-at)[:,:,None]*(q[idx,np.minimum(at+1,q.shape[1]-1)]-q[idx,at])


def movement(c,f,ref,limits,kernel,arm,shift):
    clock = 60.*f[:,2]
    t,rate,excursion = decode(c,clock,ref,limits)
    q = samples(rate,ref,t,limits,kernel)
    pose = arm.pose(q.reshape(-1,5)).reshape(len(t),5,6)
    center = pose[:,:,:3]+shift
    normal = -pose[:,:,3:]
    incoming = f[:,3:6]
    dt = (t-clock)[:,None]/60.
    a = np.array([0.,0.,-9.81])-.13*np.linalg.norm(incoming,axis=1)[:,None]*incoming
    anchor = f[:,[0,0,1]].copy()
    anchor[:,1] = -1.53
    anchor += dt*(incoming+.5*dt*a)
    # Signed normal speed at the fixed spatial anchor x equals
    # n dot C' minus (x-C) dot n' for a translating and rotating plane.
    speed = 30.*(center[:,2:]-center[:,:-2])
    turn = 30.*(normal[:,2:]-normal[:,:-2])
    n = normal[:,1:-1]
    drive = (speed*n-(anchor[:,None]-center[:,1:-1])*turn).sum(2)
    dn = n[:,::2]-n[:,1:2]
    ds = drive[:,::2]-drive[:,1:2]
    residual = np.column_stack((dn.reshape(len(t),6)/.02, ds/.10))
    protected = np.column_stack((q[:,2],drive[:,1]))
    return dict(rate=rate,center=center[:,2],normal=n,drive=drive,excursion=excursion,
                residual=residual,protected=protected)


def constrained(jac,protected,baseline):
    """One damped least-squares step in the null space, including rank loss."""
    kernel = np.eye(jac.shape[2])-np.linalg.pinv(protected,rcond=1.e-8)@protected
    a = jac@kernel
    h = np.swapaxes(a,1,2)
    free = np.linalg.solve(h@a+.001*np.eye(a.shape[2]),-h@baseline[:,:,None])
    return (kernel@free)[:,:,0]


def difference(original,trial):
    rate, other = original['rate'],trial['rate']
    return dict(position=np.linalg.norm(trial['center']-original['center'],axis=1),
                drive=abs(trial['drive'][:,1]-original['drive'][:,1]),
                edit=np.max(abs(rate-other),axis=(1,2)),
                energy=(other**2).sum((1,2))/np.maximum(1.e-20,(rate**2).sum((1,2))))


def admissible(d):
    return (d['position']<=.00025)&(d['drive']<=.01)&(d['edit']<=.05)&(d['energy']<=1.10)


def relabel(c,f,ref,limits,kernel,arm,shift):
    """Use symmetric local probes in teacher coordinates. No execution-time solver."""
    def evaluate(codes):
        m = len(codes)//len(c)
        return movement(codes,np.repeat(f,m,0),np.repeat(ref,m,0),limits,kernel,arm,shift)
    original = evaluate(c)
    if np.max(abs(c[:,10]))>6.01:
        raise ValueError('unexpected training time')
    probe = np.pad(EPS*np.diag(SCALE),((0,0),(0,1)))
    probes = c[:,None]+np.vstack((probe,-probe))
    sampled = evaluate(probes.reshape(-1,11))

    def columns(k):
        values = sampled[k].reshape(len(c),20,-1)
        return np.swapaxes((values[:,:10]-values[:,10:])/(2.*EPS),1,2)

    objective = columns('residual')
    constraints = columns('protected')
    delta = constrained(objective,constraints,original['residual'])
    delta = np.pad(delta*SCALE,((0,0),(0,1)))
    scale = np.ones(len(c))
    for _ in range(9):
        keep = np.ones(len(c),bool)
        for sign in (1,-1):
            trial = evaluate(c+sign*scale[:,None]*delta)
            keep &= admissible(difference(original,trial))
        if np.all(keep):
            break
        scale[~keep] *= .5
    scale[~keep] = 0.
    return scale[:,None]*delta,scale


def turn_degrees(m):
    chord = np.linalg.norm(m['normal'][:,2]-m['normal'][:,0],axis=1)
    return np.degrees(2.*np.arcsin(np.minimum(1.,.5*chord)))
