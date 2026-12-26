"""CL1388. New releases, constant restitution at each speed and hand drift."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import return_play as new, rebound_play as old

ROOT = Path('artifacts/cl1388_return_check')
FIRST = 138801
LEVEL = (.555,.70)
ANGLES = ((-3.3,3.4),(3.4,-3.1),(-3.6,3.5),(3.2,-3.4))
HEIGHTS = ((252,240,231,219,245,212,256,226,217),(233,222,248,240,215,258,233,220,249),
           (238,257,211,227,258,245,218,216,224),(227,249,232,217,254,232,215,238,236))
MODES = ('carry','neutral','previous')


def level(g,j):
    return None if j==8 else LEVEL[(g in (0,3))^bool(2<=j<=4)]


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1388200+seed)
    sign = 1 if g in (1,2) and 3<=j<=5 else -1
    return sign*rng.uniform(.036,.106),np.r_[sign*rng.uniform(23.,36.),rng.uniform(-4.,4.,2)]


def offers(g):
    rng = np.random.default_rng(1388000+g)
    offset = rng.uniform(-1.1,1.1)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.6,1.6)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = new.play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,2) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((7-g)%4,23880+g),wrist,offset


class Released(old.base.Ball):
    def __init__(self,rig,seed,kind):
        super().__init__(rig,seed,kind)
        self.velocity[1],self.spin = launch(seed)


@contextmanager
def setting(name):
    player,mode,folder = (old,'neutral',ROOT/'original') if name=='previous' else (new,name,ROOT)
    with patch.multiple(player,ROOT=folder,MODE=mode,Material=Released,FIRST=FIRST,
                        LEVEL=LEVEL,ANGLES=ANGLES,HEIGHTS=HEIGHTS,offers=offers,level=level,
                        adjustment=lambda *_:0.,spin=lambda s:launch(s)[1]):
        yield player


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setting(MODES[slot//4]) as run:
        run.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(slot%4):
            run.play.generate(slot%4)
