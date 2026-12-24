"""CL803. Matched warmup for all arms on new rolls, mounts and rebound laws."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from . import learned_ready as prior

ROOT=Path('artifacts/cl803_ready_replication')
ROLLS=(8.,-6.,-11.,4.)


def cases(group):
    for j,idx in enumerate((1,2,0,0,1,2,1)):
        angle=(-2.,2.,0.)[(idx+group)%3]
        key=next(prior.panel.base.base.cases(group))[0]
        key=dict(key,seed=80301+7*group+j,sign=(-1,1,0)[(2*j+group)%3])
        yield key,(.69,.76,.83)[(j+2*group)%3],angle,j
        if j==3:
            yield dict(key,seed=80329+group),None,angle,None


@contextmanager
def panel():
    with patch.object(prior,'ROOT',ROOT),patch.object(prior.study,'cases',cases), \
            patch.object(prior.study,'ROLLS',ROLLS):
        yield


def run(job):
    with panel():
        return prior.run(job)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for g in range(4) for role in prior.ROLES])))
