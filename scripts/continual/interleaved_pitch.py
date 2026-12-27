"""CL1707. Shared pitch impulse estimates for interleaved bounce and table motion."""
from pathlib import Path
import gzip
import json

import numpy as np

ROOT = Path('artifacts/cl1707_interleaved_pitch')
LOCK = '0bbbeb8cb4644e2fc6a58d9c8b94d58eb4c83d2fef7ca71a073b17530c1e776c'
PRIOR = ROOT.parent/'cl952_body_recheck/priors.json'
SOURCE = [ROOT.parent/f'cl1693_response_trial/erase-{j}.json.gz' for j in range(4)]
STEP = 360./4096.
ROLES = ('full','both','table','swap','bounce','prior')
TABLE = (1,2,3)
BOUNCE = (1,3,4)


def initial():
    state = json.loads(PRIOR.read_bytes())['broad']
    return np.r_[state['mean'],np.ravel(state['P'])]


def body(state):
    return state[..., :24].reshape(*state.shape[:-1],3,8)[..., :3].sum(-1)


def multiplier(state):
    return 1.+.5*np.clip(1.-body(state),0.,1.)


def update(state, du, q):
    """CL1702 normal equations. Both arrays are in degrees, including continuous table writes."""
    if q.shape!=(len(du)+1,3) or du.shape!=(len(du),3) or not len(du):
        raise ValueError('Pair each write with the following read')
    if not np.allclose(q/STEP,np.rint(q/STEP),atol=1e-8,rtol=0):
        raise ValueError('Expected rounded encoder read')
    a = np.lib.stride_tricks.sliding_window_view(np.pad(du,((7,0),(0,0))),8,axis=0)
    x = (np.eye(3)[None,:,:,None]*a[:,:,None,::-1]).reshape(-1,24)
    gram = np.linalg.inv(state[24:].reshape(24,24))
    rhs = gram@state[:24]+x.T@np.diff(q,axis=0).ravel()
    gram += x.T@x
    return np.r_[np.linalg.solve(gram,rhs),np.linalg.inv(gram).ravel()]


def practice(path):
    with gzip.open(path) as f:
        episodes = json.load(f)
    check = initial()
    assert len(episodes)==7 and not any(t['started'] for t in episodes[-1]['trace'])
    for j,e in enumerate(episodes[:-1]):
        assert e['offer']==j
        np.testing.assert_allclose(body(check),e['local_body'],atol=1e-8,rtol=0)
        rows = e['trace'][16:]
        k = next(i for i,v in enumerate(rows) if v['started'])
        assert k and all(t['started'] for t in rows[k:])
        q = np.array([t['encoder'] for t in rows[k:]])
        du = np.diff(np.array([t['issued'][1:4] for t in rows[k-1:-1]]),axis=0)
        check = update(check,du,q)
        yield e['seed'],du,q


def insert(bank, group):
    trace = []
    for seed,du,q in practice(SOURCE[group]):
        for i in BOUNCE:
            order = [1,0,2] if i==3 else [0,1,2]
            bank[i] = update(bank[i],du[:,order],q[:,order])
        trace.append(dict(seed=seed,n=len(du),states=body(bank).tolist()))
    return trace


def receipts(lead, f, ref, limits, u, q):
    # Index zero is the first inward observation. End before the last unmatched write.
    stop = min(int(lead+60*f[2]),len(q)-1)
    stop -= stop%2
    if stop<2:
        raise ValueError('Incomplete approach')
    step,lo,hi = limits[:,1:4]
    path = [ref[1:4]]
    for action in u[:stop,1:4]:
        path.append(np.clip(path[-1]+action*step,lo,hi))
    du = np.rad2deg(np.diff(np.array(path)[::2],axis=0))
    enc = STEP*np.rint(np.rad2deg(q[:stop+1:2,1:4])/STEP)
    return du,enc


def command_rate(bank, rate):
    rates = np.repeat(rate[None],len(ROLES),axis=0)
    rates[1:,1:4] *= multiplier(bank[1:])
    return rates
