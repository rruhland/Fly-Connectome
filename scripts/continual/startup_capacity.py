"""CL1945. Hindsight rate search at an unchanged activation."""
import numpy as np

TIMES = np.arange(0.,14.,2.)


def requests(x,w):
    if w.ndim!=3 or w.shape[1:]!=(len(TIMES),3) or not np.isfinite(w).all():
        raise ValueError("One set of three-axis knots per candidate")
    n = len(x)
    t = np.arange(n)
    f = (np.abs(t[:,None]-TIMES[None])*.5).clip(0.,1.)
    interp = .5+.5*np.cos(np.pi*f)
    y = np.repeat(x[None],len(w),axis=0)
    z = y[:,:,2:].reshape(len(w),n,3,11)
    z[:] = 0.
    z[:,:,:,0] = interp@w
    z[:,:,:,2] = 2.4
    z[:,:,:,3] = -2.56
    return y


def initial(u,start):
    return np.diff(u[start-1:,1:4],axis=0)[TIMES.astype(int)]


def value(v,z,t,deadline):
    # Only the first eligible lift. Local progress on misses avoids huge plateaus.
    ok = (t>0)&(t<deadline)
    margin = np.minimum(1000*z-45.,140.*(v-.05)).clip(-50.,20.)
    success = (v>.05)&(z>=.045)
    return np.where(ok,12.*success+4.*(success&(z>=.05))+margin*.22,-25.)


def distribution(rng,mean,sigma):
    a = rng.normal(size=(len(mean),27,len(TIMES),3))
    b = rng.normal(size=(len(mean),27,len(TIMES),1))
    children = mean[:,None]+(.7*a+.71*b)*sigma[:,None]
    return np.concatenate([mean[:,None],children],axis=1).clip(-15.,15.)
