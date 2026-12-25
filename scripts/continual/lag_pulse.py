"""CL1108. Reallocate effort in a fixed window at zero net displacement."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl1108_lag_pulse')
ROLES = ('original','front','back','rotated_front','rotated_back')
K = 4


def references(u,start,limits):
    stride,lo,hi = limits
    ref = start
    rows = []
    for v in u:
        ref = np.clip(ref+stride*v,lo,hi)
        rows.append(ref)
    return np.array(rows)


def vary(u,refs,limits,vector,end):
    if end-K<4 or np.max(abs(vector))<1.e-6:
        return u.copy()
    size = end-K
    phase = (np.arange(size)+.5)/size
    shape = np.sin(2*np.pi*phase)*np.sin(np.pi*phase)
    shape -= shape.mean()
    change = np.outer(shape,np.asarray(vector)/np.max(abs(vector)))*.24/np.max(abs(shape))
    stride,lo,hi = limits
    dr = np.cumsum(change,axis=0)*stride
    dr[-1] = 0.
    def room(current,delta,lower,upper):
        slack = np.where(delta>=0,upper-current,current-lower)
        return np.divide(slack,abs(delta),out=np.ones_like(slack),where=abs(delta)>1.e-12).min(axis=0)
    amount = np.minimum(room(u[K:end],change,-.8,.8),room(refs[K:end],dr,lo,hi))
    # A clipped baseline reference breaks the zero-sum identity. Freeze that axis.
    actual = refs[K:end]-refs[K-1:end-1]
    clipped = np.any(abs(actual-stride*u[K:end])>1.e-10,axis=0)
    amount = np.where(clipped,0.,np.clip(amount,0.,1.))
    out = u.copy()
    out[K:end] = np.clip(u[K:end]+change*amount,-.8,.8)
    return out


def candidates(u,start,limits,encoder,end):
    assert 0<end<len(u)
    refs = references(u,start,limits)
    lag = (refs[K-1]-encoder)/limits[0]
    rotated = np.roll(lag,1)
    batch = np.stack([u]+[vary(u,refs,limits,z,end) for z in (lag,-lag,rotated,-rotated)])
    for tape in batch:
        reached = references(tape,start,limits)
        np.testing.assert_allclose(reached[end-1:],refs[end-1:],rtol=0,atol=1.e-10)
        assert np.array_equal(tape[:K],u[:K]) and np.array_equal(tape[end:],u[end:])
    return batch
