"""CL691. Change the learning geometry without changing the initial motor."""
from copy import copy
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import held_transfer as old,shared_moments as body
from .held_transfer import SOURCES,digest,worker

ROOT = Path('artifacts/cl691_donor_precision')
ROLES = tuple(s+'_'+kind for s in SOURCES for kind in ('motor','precision','scale'))


def factors(bank):
    _,g,b = bank.prior
    p = np.stack([body.projection(h+1) for h in range(len(g))])
    a = p@g@p.transpose(0,2,1)
    c = np.linalg.solve(a,p@b[...,None])[...,0]
    return a,c


def transplant(motor,donor,scale=False):
    # This synthetic prior is solely for the six-dimensional drop regression.
    a,c = factors(motor)
    z,_ = factors(donor)
    g = donor.prior[1]
    if scale:
        ratio = np.trace(z,axis1=1,axis2=2)/np.trace(a,axis1=1,axis2=2)
        g = motor.prior[1]*ratio[:,None,None]
        z = a*ratio[:,None,None]
    p = np.stack([body.projection(h+1) for h in range(len(g))])
    b = (g@p.transpose(0,2,1)@c[...,None])[...,0]
    clone = copy(motor)
    clone.prior = old.warm.live.solve(g,b),g.copy(),b
    test,read = factors(clone)
    np.testing.assert_allclose(read,c,atol=2.e-11,rtol=1.e-11)
    np.testing.assert_allclose(test,z,atol=1.e-11,rtol=1.e-11)
    return clone


def cross(banks,role):
    base = banks['practice']
    motor = banks[role]
    return dict(motor=transplant(motor,base),precision=transplant(base,motor),
                scale=transplant(base,motor,True))


def checkpoints(files):
    files.update((ROOT/'PROTOCOL.md',Path(__file__),Path(body.__file__),ARCHIVE/'results.json'))
    banks,selection = ORIGINAL(files)
    for s in SOURCES:
        for k,b in cross(banks,s+'_pooled').items():
            banks[s+'_'+k] = b
    return banks,selection


ARCHIVE,ORIGINAL = old.ROOT,old.checkpoints


def run(slot):
    with patch.multiple(old,ROOT=ROOT,ROLES=ROLES,checkpoints=checkpoints):
        old.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
