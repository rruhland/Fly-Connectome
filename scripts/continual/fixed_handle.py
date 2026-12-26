"""CL1414. Change the release without any corresponding change in grip."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import steady_grip as learner, image_shift
from .steady_grip import player,motor,memory

ROOT = Path('artifacts/cl1414_fixed_handle')
MODES = ('posterior','vision','equal','mean')
FIRST = 141401
LEVEL = (.565,.675)
ANGLES = tuple((a,a) for a in (3.1,-3.5,-3.3,3.6))
SIDE = ((50,32),(39,55),(54,35),(34,53))
WRIST = (43,52,39,56)
HEIGHTS = np.random.default_rng(141400).integers(211,259,size=(4,9)).tolist()


def launch(seed):
    g,j = divmod(seed-FIRST,9)
    assert 0<=g<4
    rng = np.random.default_rng(1414100+seed)
    sign = 1 if g>=2 and 3<=j<=5 else -1
    return sign*rng.uniform(.033,.102),np.r_[sign*rng.uniform(18.,35.),rng.uniform(-5.,5.,2)]


def level(g,j):
    return None if j==8 else LEVEL[g%2]


def offers(g):
    rng = np.random.default_rng(1414200+g)
    offset = rng.uniform(-1.2,1.2)
    angle = ANGLES[g][0]
    y,z = player.play.pivot.fit.displacement(angle-offset,.099)
    wrist = (3-g,y+rng.uniform(-.008,.008),z+rng.uniform(-.006,.006),rng.uniform(-1.6,1.6))
    for j in range(9):
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,1,-1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((g+2)%4,24140+g),wrist,offset


@contextmanager
def condition(name):
    assert name in MODES
    class Comparison(memory.Memory):
        def read(self,anchor):
            if name=='equal':
                return image_shift.equal(self.entries,anchor),None
            if name=='mean':
                return anchor+float(np.mean([y-x for x,y in self.entries])),None
            return super().read(anchor)

    base = learner.releases.condition('vision') if name=='vision' else learner.condition('fresh')
    with (patch.multiple(motor.fresh,FIRST=FIRST,LEVEL=LEVEL,ANGLES=ANGLES,SIDE=SIDE,WRIST=WRIST,
                         HEIGHTS=HEIGHTS,offers=offers,level=level,launch=launch),
          patch.object(learner.releases,'launch',launch),
          patch.object(memory,'Memory',Comparison),base as run,patch.object(run,'ROOT',ROOT/name)):
        yield run


if __name__=='__main__':
    slot = int(sys.argv[1])
    g = slot%4
    with condition(MODES[slot//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
