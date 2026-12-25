"""CL1107. Match the revised movement while preserving the issued prefix."""
import numpy as np
from functools import lru_cache

from . import swing_states as source,stroke_attribution as old
from .stroke_attribution import memory,prior
from .inward_play import fit,K

ROLES = ('original','immediate','smooth','fixed','cold','later')


@lru_cache(None)
def energy(n):
    d = np.diff(np.eye(n+4),n=2,axis=0)
    return d.T@d


def bounded(h,linear,feasible):
    """Minimum of a quadratic with one sum constraint and per-rate bounds."""
    n = len(h)
    x = feasible.copy()
    total = x.sum()
    active = np.zeros(n)
    if abs(total)>=.8*n-1.e-12:
        return x
    for _ in range(4*n+4):
        free = active==0
        m = int(free.sum())
        if m==0:
            return x
        a = np.ones((m+1,m+1))
        a[-1,-1] = 0.
        a[:-1,:-1] = h[free][:,free]
        goal = np.linalg.solve(a,np.r_[-linear[free]-h[free][:,~free]@x[~free],total-x[~free].sum()])
        delta = goal[:-1]-x[free]
        outside = np.where(abs(goal[:-1])>.8+1.e-11)[0]
        if len(outside):
            signs = np.sign(goal[outside])
            steps = (.8*signs-x[free][outside])/delta[outside]
            j = np.argmin(steps)
            x[free] += np.clip(steps[j],0.,1.)*delta
            index = np.flatnonzero(free)[outside[j]]
            x[index] = .8*signs[j]
            active[index] = signs[j]
            continue
        x[free] = goal[:-1]
        violation = (h@x+linear+goal[-1])*active
        if max(violation)<=1.e-10:
            return np.clip(x,-.8,.8)
        active[np.argmax(violation)] = 0
    raise RuntimeError('Splice did not converge')


def smooth(u,end):
    # Only the unissued rates change. Preserve both boundary rates on each side.
    v = u.copy()
    cost = energy(end-K)
    n = end-K
    part = u[K-2:end+2]
    h = cost[2:-2,2:-2]
    bias = cost[2:-2][:,[0,1,n+2,n+3]]@part[[0,1,-2,-1]]
    for i in range(u.shape[1]):
        v[K:end,i] = bounded(h,bias[:,i],u[K:end,i])
    return v


def end_at(f):
    return max(2*K,min(14,int(f[2]*60)-4))


def join(initial,new):
    u = new.copy()
    u[K:2*K] += (new[:K]-initial[:K]).mean(axis=0)
    u[:K] = initial[:K]
    return np.clip(u,-.8,.8)


def predictions(files):
    warm = fit.read(909,'carry',files)
    _,init = fit.roll(warm,[fit.Online(),fit.Online()])
    games = fit.read(1102,'original',files)
    rows,_ = fit.roll(games,init)
    return {(r['game'],r['leg']):r for r in rows}


def actions(bank,ref,limits,r,row):
    f = np.array(r['choice']['f'])
    original = old.replay(bank,f,ref,limits,r['revision'])
    if not row['leg']:
        return np.stack([original]*len(ROLES)),0
    initial = memory.read(bank,f,ref,limits)
    end = end_at(f)
    batch = [original]
    for k in ('inward','inward_fixed','inward_cold','later'):
        x = np.array(row['label'] if k=='later' else row['pred'][k])
        v = join(initial,memory.read(bank,x,ref,limits))
        if k=='inward':
            batch.append(v)
        batch.append(smooth(v,end))
    return np.stack(batch),end
