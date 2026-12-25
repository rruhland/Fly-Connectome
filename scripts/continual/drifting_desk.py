"""CL1096. A stable desk with changed release and grip. Simulation only."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import one_setup as old
from .one_setup import play,prior,source

ROOT = Path('artifacts/cl1096_drifting_desk')
ROLES = ('carry','static')
AGES = (35,45,28,53)
LEVELS = (.64,.59,.62,.67)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1096000+g)
    angle = 4.5+.5*g
    offset = rng.uniform(-1.3,1.3)
    y,z = play.pivot.fit.displacement(angle-offset,.104)
    wrist = ((g+1)%4,y+rng.uniform(-.010,.010),z+rng.uniform(-.007,.007),rng.uniform(-2,2))
    place = ((g+2)%4,19600+g)
    for j in range(9):
        key = dict(seed=109601+9*g+j,sign=(-1,1,1,-1)[g],flex=g!=3,
                   mode='slow' if g in (1,2) else 'roll',swap=False)
        yield (key,LEVELS[g] if j<8 else None,angle,j),place,wrist,offset


@contextmanager
def setup():
    desk = play.sim.play.desk
    class Drop(desk.World):
        def __init__(self,rig,seed,kind):
            super().__init__(rig,seed,kind)
            self.start[2] += .040
            self.ball[:] = self.start
            self.velocity[1] -= .065
    with (old.setup(),patch.object(prior.clocks,'AGES',AGES),patch.object(desk,'World',Drop),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
