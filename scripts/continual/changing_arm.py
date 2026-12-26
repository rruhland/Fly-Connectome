"""CL1336. Four response cycles with staggered changes to grip and ball."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import lift_choice as prior
from .lift_choice import play,player,desk,camera_carry,changing_clock,INITIAL,weights,ROLES

ROOT = Path('artifacts/cl1336_changing_arm')
MODES = ('online','initial','original')
MODE = 'online'
FIRST = 133601
LEVEL = (.575,.69)
HEIGHTS = ((242,269,237,254,241,266,225,247,252),(258,238,271,249,223,233,257,240,266),
           (270,227,244,256,267,240,248,228,255),(243,225,258,261,239,246,270,250,236))
ANGLES = ((-3.2,3.8),(3.4,-3.9),(-3.2,3.3),(3.1,-3.6))


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


def level(g,j):
    return None if j==8 else LEVEL[(g in (0,3))^int(2<=j<=4)]


def spin(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1336000+seed)
    sign = 1 if g in (1,3) and 3<=j<=5 else -1
    return np.r_[sign*rng.uniform(13.,27.),rng.uniform(-5.,5.,2)]


def offers(g):
    rng = np.random.default_rng(1336000+g)
    offset = rng.uniform(-1.1,1.1)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.5,1.5)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((4-g)%4,23360+g),wrist,offset


@contextmanager
def setup(g):
    with (patch.multiple(prior.prior,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,spin=spin,
                         offers=offers,LEVEL=LEVEL),
          patch.multiple(prior,MODE=MODE,ROOT=ROOT),prior.setup(g),
          patch.object(play,'SCRIPT','changing_arm')):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    MODE = MODES[slot//4]
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
