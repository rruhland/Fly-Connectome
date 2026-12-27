"""CL1922. Delay-line readout over already issued encoder increments."""
import numpy as np

N = 13
HISTORY = 8
SIZE = 2*N + HISTORY
MARKER = 1922.


def basis(n, horizon):
    """One-sided activation. No dependence on the number of future reads."""
    if n < 0 or not np.isfinite(horizon):
        raise ValueError("Invalid public forecast")
    t = np.arange(n)-horizon-2.
    return np.exp(-.5*((t[:,None]-1.5*np.arange(N))/1.12)**2)/1.8 * t[:,None].clip(0.,1.)


def history(v, n):
    """Zero-padded past issued rates in counts, ordered from most recent."""
    if n < 0 or v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Expected three finite pitch rates per read")
    values = np.pad(v, ((HISTORY,max(0,n-len(v))), (0,0)))
    return np.stack([values[k:k+n] for k in range(HISTORY-1,-1,-1)], axis=-1)


def control(mixed,horizon,w,borrow=None):
    """Augment CL1911 with a smooth residual and either live or borrowed rates."""
    mixed,w = np.asarray(mixed,float),np.asarray(w,float)
    if (mixed.ndim!=2 or mixed.shape[1]!=35 or w.ndim!=2 or w.shape[1]!=SIZE
            or not np.isfinite(w).all() or not np.isfinite(mixed).all()):
        raise ValueError("Invalid rates or weights")
    n = len(mixed)
    z = basis(n,horizon)
    gate = (np.arange(n)-horizon-2.).clip(0.,1.)
    x = np.repeat(mixed[None],len(w),axis=0)
    a = x[:,:,2:].reshape(len(w),n,3,11)
    i = gate>0
    if (not np.allclose(a[:,i,:,2],2.4) or not np.allclose(a[:,i,:,3],-2.56)
            or np.any(a[:,i,:,4:]!=0)):
        raise ValueError("Need CL1911 mixed rates after forecast")
    a[:,:,:,0] += (w[:,:N]@z.T)[:,:,None]
    a[:,:,:,1] += (w[:,N:2*N]@z.T)[:,:,None]
    lag = w[:,2*N:]
    if borrow is None:
        a[:,i,:,2:10] = (lag[:,None,None,:]*gate[None,i,None,None])
        a[:,i,:,10] = MARKER
    else:
        v = history(np.asarray(borrow,float),n)
        a[:,:,:,0] += np.einsum('bt,njt->bnj',lag,v)*gate[None,:,None]
    return x


def inject(source):
    """Add the live lag readout to a temporary build. Preserve the stock limiter."""
    key = 'double delta=std::floor(raw+.32*v[i]-.10*u[i]+.5);'
    if source.count(key)!=1:
        raise ValueError("Unexpected drive loop")
    return source.replace(key, """
            if(a[10]==1922.) {
                raw=a[0]+a[1]*z+2.4*u[i]/24.-2.56*v[i]/8.;
                for(int k=0;k<8;k++) raw+=a[k+2]*du[i][k]/tick;
            }
            """+key)
