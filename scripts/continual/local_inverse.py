"""CL462. Transfer coefficients separately from their precision."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import six_seconds as test

ROOT = Path('artifacts/cl462_local_inverse')
ROLES = ('scaled','diagonal')


def temporary(policy,mode):
    target = np.linalg.solve(policy.gram,policy.target[...,None])
    if mode=='scaled':
        n = 5*len(policy.gram)**2
        scale = n/policy.n
        policy.gram *= scale
        policy.target *= scale
        policy.n = n
    elif mode=='diagonal':
        policy.gram = test.snapshot.achieved_motion.Policy(policy.stride).gram
        policy.target = (policy.gram@target)[...,0]
        policy.n = 0
    else:
        raise ValueError(mode)
    np.testing.assert_allclose(np.linalg.solve(policy.gram,policy.target[...,None]),target,atol=1.e-12)


def run(slot):
    from . import achieved_drop as base
    write = base._write
    def build(role,base,factor):
        bus = test.snapshot.restore(slow=True)
        temporary(bus.player.model,role)
        return test.interface.Limited(bus,False).step
    def save(path,data):
        for f in (Path(test.__file__),Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path,data)
    with patch.multiple(test,ROOT=ROOT,ROLES=ROLES,build=build),patch.object(base,'_write',save):
        test.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
