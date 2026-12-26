"""CL1391. Independent variation of release, mount, clock and contact conditions."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import local_pitch as local
from .local_pitch import panel,player

ROOT = Path('artifacts/cl1391_local_rooms')
FIRST = 139101
LEVEL = (.57,.67)
MODES = ('local','frozen')
ANGLES = ((3.5,-3.6),(-3.2,3.7),(3.2,-3.1),(-3.7,3.2))
HEIGHTS = ((224,256,211,251,235,219,245,242,220),(247,219,236,213,255,230,242,218,236),
           (228,212,256,224,243,239,228,249,232),(257,238,218,243,224,248,212,231,237))
SIDE = ((36,56),(52,34),(33,50),(49,31))
WRIST = (55,42,37,51)


def level(g,j):
    return None if j==8 else LEVEL[(g in (1,2))^bool(2<=j<=4)]


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1391100+seed)
    sign = 1 if g in (0,3) and 3<=j<=5 else -1
    return sign*rng.uniform(.031,.098),np.r_[sign*rng.uniform(16.,34.),rng.uniform(-5.,5.,2)]


def offers(g):
    rng = np.random.default_rng(1391000+g)
    offset = rng.uniform(-1.2,1.2)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.6,1.6)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = player.play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(1,-1,1,-1)[g],flex=True,
                   mode='slow' if g in (1,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((4-g)%4,23910+g),wrist,offset


@contextmanager
def roster():
    with (patch.multiple(panel,FIRST=FIRST,LEVEL=LEVEL,HEIGHTS=HEIGHTS,ANGLES=ANGLES,
                         offers=offers,level=level,launch=launch),
          patch.multiple(player.base.prior,SIDE=SIDE,WRIST=WRIST),
          patch.object(local,'ROOT',ROOT)):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with roster(),local.setting(MODES[slot//4]) as run:
        run.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(slot%4):
            run.play.generate(slot%4)
