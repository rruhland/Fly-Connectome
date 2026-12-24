"""CL983. Carry a visual reference across changes in blade placement."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np

from . import grip_pivot as fit,mount_play as base

ROOT = Path('artifacts/cl983_pivot_play')
ROLES = ('recall','original','distance','first','latest','fixed')
SOURCE = fit.ROOT/'results.json'


def offers(g):
    for j in range(7):
        key = dict(seed=98301+7*g+j,sign=(1,-1,0)[(g+2*j)%3],flex=bool((g+j)%2),
                   mode='slow' if g%2 else 'roll',swap=False)
        level = None if j==6 else (.74,.83)[(g//2+j)%2]
        b = int(j in (2,3))
        angle = (1.5,-2.25,-1.75,1.25,-1.5,2.,2.)[j]*(-1)**g
        rng = np.random.default_rng(983000+key['seed'])
        u,v = rng.uniform(-.006,.006),rng.uniform(-.003,.003)
        y,z = fit.displacement(angle,(.085,.110,.100,.090)[g])
        wrist = ((g+1+2*b)%4,y+u+.010*(-1)**(g+b),z+v+.007*(-1)**(g//2+b),
                 1.5*(-1)**(g//2+g+b))
        yield (key,level,angle,j),((3*g+j)%4,3400+7*g+j),wrist


def read(model,old,entries,x,k):
    if k=='first':
        if x:
            for a,y in entries:
                d = np.subtract(x,a)
                if fit.probability(model,d)>=.5:
                    return y+float(np.dot(model['slope'],d))
        return base.learn.estimate(old,[],x,'fixed')
    return fit.predict(model,old,entries,x)['relative' if k=='recall' else k]


@contextmanager
def setup():
    model = json.loads(SOURCE.read_text())['model']
    with patch.multiple(base,ROOT=ROOT,ROLES=ROLES,offers=offers,read=lambda *a:read(model,*a)):
        yield


if __name__=='__main__':
    with setup():
        base.generate(int(sys.argv[1]))
