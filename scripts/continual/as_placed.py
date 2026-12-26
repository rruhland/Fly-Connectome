"""CL1420. Transfer on four new setups as placed, with independent changes."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import fixed_handle as source, untouched
from .untouched import learner

ROOT = Path('artifacts/cl1420_as_placed')
FIRST = 142001
LEVEL = (.565,.68)
ANGLES = ((-3.4,3.2),(3.5,3.5),(3.2,-3.6),(-3.3,-3.3))
SIDE = ((33,54),(54,37),(50,33),(36,55))
WRIST = (53,39,56,42)
HEIGHTS = np.random.default_rng(142000).integers(211,259,size=(4,9)).tolist()
MODES = ('vision','frozen','zero')


def level(g,j):
    return None if j==8 else LEVEL[(g in (0,3))^bool(2<=j<=4)]


def launch(seed):
    rng = np.random.default_rng(1420100+seed)
    drift,spin = rng.choice([-1,1],2)
    return drift*rng.uniform(.035,.103),np.r_[spin*rng.uniform(17.,35.),rng.uniform(-5.,5.,2)]


def offers(g):
    rng = np.random.default_rng(1420200+g)
    offset = rng.uniform(-1.2,1.2)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-2.8,2.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = source.player.play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(1,-1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,1) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((g+1)%4,24200+g),wrist,offset


@contextmanager
def condition(mode):
    assert mode in MODES
    base = learner.passive if mode=='zero' else learner
    with (patch.multiple(source,FIRST=FIRST,LEVEL=LEVEL,ANGLES=ANGLES,HEIGHTS=HEIGHTS,SIDE=SIDE,
                         WRIST=WRIST,level=level,offers=offers,launch=launch),
          base.condition('vision') as run,patch.object(untouched.camera,'initial',untouched.fixed)):
        original = run.setup
        @contextmanager
        def setup(g):
            with original(g),patch.object(run,'MODE','frozen' if mode=='frozen' else 'local'):
                yield
        with patch.multiple(run,ROOT=ROOT/mode,setup=setup):
            yield run


if __name__=='__main__':
    slot = int(sys.argv[1])
    g = slot%4
    with condition(MODES[slot//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
