"""CL1597. Direct compensation for errors in terminal displacement and rate."""
from pathlib import Path

import numpy as np

from . import intercept_memory as motor, measured_practice as response

ROOT = Path('artifacts/cl1597_terminal_lag')
LOCK = 'b328b55cd33224cf146aa8414a646cfcadd2add0d609d9a28ca0b6dad5c46811'
ROLES = ('original','position','speed','both','rotate')


def integrated(bank,f):
    ids,w = motor.address(bank[0],f)
    return w@bank[1][ids]


def practice(bank,games):
    observations = []
    seen = set()
    for g in games:
        point, = g['points']
        seen.add(point['card']['id'])
        obs = point['obs']
        for j,r in enumerate(g['requests']):
            if not j or r['revision']['length']<=4:
                continue
            assert not r['revision']['changed']
            t = r['tick']
            f = np.asarray(r['choice']['f'])
            code = integrated(bank,f)
            end = min(t+46,r.get('recovery',t+46))
            q = np.asarray([o[2][:5] for o in obs[t:end]])
            ref = np.asarray(obs[t][3][:5])
            sample = response.sample(code,60*f[2],q,ref)
            if sample is not None:
                observations.append(sample)
    return response.fit(observations),np.asarray(observations),seen


def transform(code,clock,w,role):
    if role not in ROLES:
        raise ValueError(role)
    if role=='original':
        return code.copy()
    error = np.roll(w,2,axis=0) if role=='rotate' else w.copy()
    if role=='position':
        error[:,:,1] = 0.
    elif role=='speed':
        error[:,:,0] = 0.
    t = max(7.,clock+code[10])
    reference = np.array([[t-4.5,4.],[0.,1.]])
    system = reference+error.transpose(0,2,1)
    goal = code[:10].reshape((2,5)).T
    rates = np.linalg.solve(system,goal[:,:,None])[:,:,0]
    request = reference@rates.T
    return np.r_[request.ravel(),code[10]]


def issue(bank,f,ref,limits,w,role):
    c = integrated(bank,f)
    clock = 60*f[2]
    return motor.decode(transform(c,clock,w,role),clock,ref,limits)
