"""CL1111. Recover the exact strike behind CL925's geometric feasibility test."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import early_reach as model
from .early_reach import fit,prior

ROOT = Path('artifacts/cl1111_free_stance')
ROLES = ('original','usual','deficit','full')


def recover(arm,shift,ref,cap,f,limits,expected):
    last = {}
    residual = fit.residual

    def record(h,body,offset,start,*args):
        e = residual(h,body,offset,start,*args)
        last.update(h=h,initial=start,e=e)
        return e

    with patch.object(fit,'residual',record):
        report = model.solve(arm,shift,ref,cap,f,limits,'free')
    assert report==expected
    h,initial,e = last['h'],last['initial'],last['e']
    clock = 60*f[2]
    t,q,u,v = fit.endpoints(h,initial,cap,clock)
    assert not u.any()
    # Identify the selected row by the published time and optical residuals.
    target = np.array([report[k] for k in ('ticks','radius','exit','y')])
    x = fit.target(f,h)[0]
    values = np.column_stack([t[:,0]-clock,np.linalg.norm(e[:,1:4],axis=1)*.037,
                              np.linalg.norm(e[:,4:7],axis=1)*.37,x[:,1]])
    ids = np.flatnonzero(np.max(abs(values-target),axis=1)<1.e-12)
    i = ids[0]
    np.testing.assert_allclose(q[ids],np.broadcast_to(q[i],q[ids].shape),atol=1.e-8)
    np.testing.assert_allclose(v[ids],np.broadcast_to(v[i],v[ids].shape),atol=1.e-8)
    return np.r_[q[i],v[i],t[i,0]]


def starts(ref,code,cap):
    goal = code[:5]-4*code[5:10]
    delta = goal-ref
    deficit = np.sign(delta)*np.maximum(0.,abs(delta)-(code[10]-4.5)*cap)
    return dict(usual=ref,deficit=ref+deficit,full=goal)


def movement(code,ref,limits):
    return prior.memory.decode(np.r_[code[:5]-ref,code[5:10],0.],code[10],ref,limits)
