"""CL1094. Stable, unfamiliar desktop installations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import early_request as old
from .early_request import play,source,prior

ROOT = Path('artifacts/cl1094_one_setup')
ROLES = ('carry','once','static')
AGES = (52,35,64,44)
LEVELS = (.74,.67,.70,.78)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1094000+g)
    angle = (1.5,3.4,-2.7,-1.9)[g]
    offset = rng.uniform(-1.3,1.3)
    y,z = play.pivot.fit.displacement(angle-offset,.104)
    wrist = ((g+2)%4,y+rng.uniform(-.010,.010),z+rng.uniform(-.007,.007),rng.uniform(-2,2))
    place = ((g+3)%4,19400+g)
    for j in range(9):
        key = dict(seed=109401+9*g+j,sign=(-1,1,1,-1)[g],flex=g!=3,
                   mode='slow' if g in (1,2) else 'roll',swap=False)
        yield (key,LEVELS[g] if j<8 else None,angle,j),place,wrist,offset


@contextmanager
def setup():
    with (old.setup(),patch.object(prior.clocks,'AGES',AGES),
          patch.multiple(play,ROOT=ROOT,SCRIPT='one_setup',ROLES=ROLES,offers=offers)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
