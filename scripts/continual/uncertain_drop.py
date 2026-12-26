"""CL1327. Shorter drops with changed rebound, changing mount and persistent drift."""
from contextlib import contextmanager
import json
import sys
from unittest.mock import patch
import numpy as np

from . import sliding_switch as prior
from .uncertain_fit import BANK,ROOT
from .sliding_switch import play,player,desk,camera_carry,changing_clock,INITIAL

FIRST = 132701
MODE = 'learned'
ROLES = ('online','constant')
LEVEL = (.50,.615)
HEIGHTS = ((216,240,186,254,217,199,239,222,235),(243,199,221,212,256,194,224,231,196),
           (225,204,253,192,240,213,223,259,210),(230,246,213,203,234,258,189,216,228))
ANGLES = ((-3.3,3.7),(3.5,-4.1),(-3.7,3.4),(3.8,-3.2))
OLD = prior.weights


def weights():
    return json.loads(BANK.read_text())['w'] if MODE=='learned' else OLD()


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


def level(g,j):
    return None if j==8 else LEVEL[(g in (1,2))^int(2<=j<=4)]


def spin(seed):
    rng = np.random.default_rng(1327000+seed)
    return np.r_[-rng.uniform(16.,30.),rng.uniform(-5.,5.,2)]


def offers(g):
    rng = np.random.default_rng(1327000+g)
    offset = rng.uniform(-1.1,1.1)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.5,1.5)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((5-g)%4,23270+g),wrist,offset


@contextmanager
def setup(g):
    with (patch.multiple(prior,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,weights=weights,spin=spin,
                         offers=offers,ROOT=ROOT/MODE,ROLES=ROLES,LEVEL=LEVEL),prior.setup(g)):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    if slot>=4:
        MODE,ROLES = 'original',('online',)
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
