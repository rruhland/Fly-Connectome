"""CL1136. Test a frozen feedback rule on four new flexible installations."""
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
import numpy as np

from . import exit_memory as run, setup_transfer as template
from .exit_memory import play,old,desk
from .setup_transfer import tools,prior

ROOT = Path('artifacts/cl1136_exit_transfer')
ROLES = ('zero','first','online')
AGES = (44,56,35,49)
BLADES = dict(a=[(11.,2.5,.49),(30.,5.4,.21)],b=[(17.,3.1,.45),(37.,8.,.28)],
              c=[(13.,2.2,.31),(32.,6.,.43)],d=[(9.,1.9,.53),(23.,5.4,.17)])


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1136000+g)
    angle = (5.5,-4.4,3.,-2.5)[g]
    offset = rng.uniform(-1.4,1.4)
    y,z = play.pivot.fit.displacement(angle-offset,.101)
    wrist = ((2-g)%4,y+rng.uniform(-.01,.01),z+rng.uniform(-.007,.007),rng.uniform(-2,2))
    place = ((3*g+1)%4,21360+g)
    before,after = ((.67,.78),(.74,.6),(.61,.8),(.77,.64))[g]
    for j in range(9):
        key = dict(seed=113601+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        level = None if j==8 else after if 1<=j<=4 else before
        yield (key,level,angle,j),place,wrist,offset


def pooled(*_):
    return mean(old.old.archive())


class Memory(run.Memory):
    def __init__(self,role):
        with patch.object(old.old,'restore',pooled):
            super().__init__(role,0)
        self.zero = role=='zero'

    def learn(self,lesson):
        if not self.zero:
            super().learn(lesson)


@contextmanager
def setup(g):
    with (desk.setup(),patch.object(prior.clocks,'AGES',AGES),
          patch.object(tools,'TOOLS',tuple(BLADES)),patch.object(tools.blades,'BLADES',BLADES),
          patch.multiple(play,ROOT=ROOT,SCRIPT='exit_memory',ROLES=ROLES,
                         Calibration=Memory,episode=run.episode,offers=offers)):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
