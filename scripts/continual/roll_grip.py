"""CL1148. New optical, mechanical and release histories with unsignaled changes."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import blade_roll_play as player
from .blade_roll_play import play,desk,old,prior

ROOT = Path('artifacts/cl1148_roll_grip')
ROLES = ('plain','blade','pitch','adapt')
AGES = (59,36,46,32)
BLADES = dict(a=[(16.,3.2,.43),(32.,7.1,.29)],b=[(10.,2.2,.57),(27.,6.4,.16)],
              c=[(20.,4.2,.51),(39.,7.4,.21)],d=[(12.,2.8,.48),(28.,6.2,.25)])


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1148000+g)
    offset = rng.uniform(-1.3,1.3)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    place = ((g+2)%4,21480+g)
    before,after = ((.68,.81),(.76,.63),(.79,.66),(.64,.77))[g]
    for j in range(9):
        angle = ((-3.2,3.9),(4.5,-3.7),(-4.6,2.2),(2.3,-4.1))[g][int(4<=j<=6)]
        y,z = play.pivot.fit.displacement(angle-offset,.1)
        wrist = ((1-g)%4,y+dy,z+dz,pitch)
        key = dict(seed=114801+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,2) else 'roll',swap=False)
        level = None if j==8 else after if 1<=j<=4 else before
        yield (key,level,angle,j),place,wrist,offset


def shift(g,j):
    return ((9.,-6.),(-8.,7.),(6.,-8.),(-7.,9.))[g][int(2<=j<=5)]


class Plain(player.fit.Memory):
    def start(self,reading,encoder,mount):
        return dict(pred=None,angle=0.)


class Memory(player.Memory):
    def __init__(self,role):
        super().__init__(role)
        if role=='plain':
            self.view = Plain(role)


@contextmanager
def episode(engine,g,item,last,learner):
    with prior.roll_scene(shift(g,item[0][3])),player.observe(engine,g,item,last,learner) as out:
        yield out


@contextmanager
def setup(g):
    with (player.setup(g),patch.object(old.prior.clocks,'AGES',AGES),
          patch.object(old.tools,'TOOLS',tuple(BLADES)),patch.object(old.tools.blades,'BLADES',BLADES),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers,Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
