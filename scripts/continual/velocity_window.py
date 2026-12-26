"""CL1501. A linear rate correction learned from disjoint issued and measured histories."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import queued_motion_trials as trial

ROOT = Path('artifacts/cl1501_velocity_window')
ROLES = ('prior','axis','pooled','shifted')
LENGTH = 8


def learn(held):
    gram = .001*np.tile(np.eye(LENGTH),(5,1,1))
    target = np.zeros((5,LENGTH))
    n = 0
    for g in json.loads(gzip.decompress(trial.SOURCE.read_bytes()))['games']:
        assert g['complete']
        for p in g['points']:
            assert p['card']['id'] not in held
            q,ref = np.array([s[2:] for s in p['obs']]).transpose(1,0,2)
            v = np.diff(q,axis=0)
            r = np.diff(ref,axis=0)
            # No smoothing across a point boundary.
            x = np.lib.stride_tricks.sliding_window_view(r,LENGTH,axis=0)[:,:,::-1]
            gram += np.einsum('tai,taj->aij',x,x)
            target += np.einsum('tai,ta->ai',x,v[LENGTH-1:])
            n += len(x)
    return np.linalg.solve(gram,target[:,:,None])[:,:,0],n


def window(at):
    k = int(np.rint(at))
    if not 5<=k<=42:
        raise ValueError('Outside the command horizon')
    # Read k measures the output of exchange k-1.
    return k-1+np.arange(-2,3)


def correct(rate,terminal,at,limits,filters):
    steps = len(rate)
    k = window(at)
    j = int(np.rint(at))
    d = np.arange(steps)[:,None]-np.arange(steps)
    a = np.where((d>=0)&(d<LENGTH),filters[:,np.clip(d,0,LENGTH-1)],0.)
    # Linear map from the old desired trajectory to bounded changes in it.
    # Preserve the predicted crossing position and terminal displacement.
    vel = a[:,k,:]
    err = terminal[:,None]/limits[0,:,None] - np.einsum('aki,ia->ak',vel,rate)
    q = a[:,:j,:].sum(1)
    identity = np.eye(steps)
    smooth = np.diff(np.pad(identity,((1,1),(0,0))),axis=0)
    h = np.einsum('aki,akj->aij',vel,vel)
    h += 3*q[:,:,None]*q[:,None,:]+3*np.ones_like(identity)
    h += .1*identity+.6*smooth.T@smooth
    rhs = np.einsum('aki,ak->ai',vel,err)
    delta = np.linalg.solve(h,rhs[:,:,None])[:,:,0].T
    return np.clip(rate+delta,-.8,.8)


def movements(rate,terminal,at,limits,filters):
    alternatives = [filters,np.tile(filters.mean(0),(5,1)),np.roll(filters,1,axis=0)]
    return np.stack([rate,*[correct(rate,terminal,at,limits,w) for w in alternatives]])


def rates(q,terminal,at):
    delta = np.diff(q,axis=0)
    ids = window(at)
    if max(ids)>=len(delta):
        return
    v = delta[ids]@terminal/np.linalg.norm(terminal)
    return (60*v).tolist()
