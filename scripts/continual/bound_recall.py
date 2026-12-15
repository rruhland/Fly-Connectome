"""CL270. Reallocate the readout's residual at active joint limits."""
import numpy as np
from . import pose_recall as path

ROLES = ('original','clip','redistribute','fixed_time')


def covariance(bank,j):
    r = bank['readout'][j]
    c = np.diag(path.SCALES**2)-r@np.linalg.solve(bank['metric'][j],r.T)
    return .5*(c+c.T)


def adjust(mean,cov,lo,hi,clock=None):
    assert (lo<=hi).all()
    z = mean.copy()
    c = cov.copy()
    for step in range(len(z)):
        delta = np.clip(z,lo,hi)-z
        if step==0 and clock is not None:
            i,amount = 5,clock-z[5]
        else:
            i = int(np.argmax(np.abs(delta)/path.SCALES))
            amount = delta[i]
            if not amount:
                break
        assert c[i,i]>0.
        weight = c[:,i]/c[i,i]
        z += weight*amount
        if step==0 and clock is not None:
            z[i] = clock
        else:
            z[i] = lo[i] if amount>0 else hi[i]
        c -= np.outer(weight,c[i])
        c[i,:] = c[:,i] = 0.
    assert (z>=lo).all() and (z<=hi).all()
    return z


def issue(bank,f,h,n):
    ref = np.array(h['ref'][:5])
    j,goal,clock = path.retrieve(bank,f,np.r_[h['q'][:5],ref],'metric')
    rate = bank['rate'][j]
    limits = bank['limits']
    def move(q,t):
        return path.motion(q,rate,t,ref,limits,n)
    first = move(goal,clock)
    lower,upper = limits[1:,:5]
    clipped = np.clip(goal,lower,upper)
    if np.array_equal(goal,clipped):
        return j,False,np.stack([first]*4)
    e,_,t = path.differences(bank,f)
    raw = bank['readout'][j]@e[j]
    cov = covariance(bank,j)
    q = bank['goal'][j]
    lo = np.maximum(-1.5*path.SCALES,np.r_[lower-q,-np.inf])
    hi = np.minimum(1.5*path.SCALES,np.r_[upper-q,np.inf])
    out = [first,move(clipped,clock)]
    for fixed in (None,np.clip(raw[5],lo[5],hi[5])):
        change = adjust(raw,cov,lo,hi,fixed)
        out.append(move(q+change[:5],clock if fixed is not None else 60*(t[j]+change[5])))
    return j,True,np.stack(out)
