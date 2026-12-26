"""CL1343. Persistent vs changing releases with inward approach and outward rebound."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import short_follow as prior, sliding_drop as slide
from .short_follow import play,player,desk,camera_carry,changing_clock,INITIAL,weights,ROLES

ROOT = Path('artifacts/cl1343_hand_release')
FIRST = 134301
HEIGHTS = ((232,240,219,212,258,234,228,256,222),(249,238,204,225,257,242,236,221,213),
           (224,260,237,213,239,257,206,246,221),(252,216,244,227,255,234,212,240,236))
LEVEL = (.555,.61)
ANGLES = tuple((x,x) for x in (-2.7,3.4,3.1,-3.2))
MODES = ('online','vision')
MODE = 'initial'


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


def level(g,j):
    return None if j==8 else LEVEL[g%2]


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    assert 0<=g<4
    rng = np.random.default_rng(1343000+seed)
    sign = 1 if g>=2 and 3<=j<=5 else -1
    return sign*rng.uniform(.036,.106),np.r_[sign*rng.uniform(23.,36.),rng.uniform(-4.,4.,2)]


def offers(g):
    rng = np.random.default_rng(1343000+g)
    offset = rng.uniform(-1.1,1.1)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.5,1.5)
    angle = ANGLES[g][0]
    y,z = play.pivot.fit.displacement(angle-offset,.099)
    wrist = ((g+2)%4,y+dy,z+dz,pitch)
    for j in range(9):
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((7-g)%4,23430+g),wrist,offset


class Released(slide.Ball):
    def __init__(self,rig,seed,kind):
        super().__init__(rig,seed,kind)
        self.velocity[1],self.spin = launch(seed)


@contextmanager
def setup(g):
    with (patch.multiple(prior,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,offers=offers,LEVEL=LEVEL,
                         spin=lambda s:launch(s)[1],ROOT=ROOT),
          patch.object(slide,'Ball',Released),prior.setup(g),patch.object(play,'SCRIPT','hand_release')):
        yield


@contextmanager
def variant(name):
    global ROOT
    base = ROOT
    @contextmanager
    def install(g):
        with setup(g):
            class Memory(play.Calibration):
                def read(self,x):
                    if name=='vision':
                        with patch.object(self,'role','anchor'):
                            return super().read(x)
                    return super().read(x)
            with patch.object(play,'Calibration',Memory):
                yield
    ROOT = base/name
    try:
        yield install
    finally:
        ROOT = base


if __name__=='__main__':
    slot = int(sys.argv[1])
    with variant(MODES[slot//4]) as install:
        path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with install(slot%4):
            play.generate(slot%4)
