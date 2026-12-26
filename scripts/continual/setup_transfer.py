"""CL1124. Two calibration poses on four new simulated desk installations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import centered_setup as centered, blade_sessions as tools
from .centered_setup import desk,play,prior,source,ROLES

ROOT = Path('artifacts/cl1124_setup_transfer')
AGES = (58,30,48,39)
ANGLES = (-4.8,3.6,-2.8,5.1)
LEVELS = (.62,.75,.79,.65)
BLADES = dict(a=[(10.,2.1,.47),(29.,5.5,.20)],b=[(20.,3.9,.51),(44.,10.,.15)],
              c=[(14.,3.5,.26),(33.,6.,.47)],d=[(8.5,1.9,.57),(21.,5.7,.12)])


def offers(g):
    rng = np.random.default_rng(1124000+g)
    angle = ANGLES[g]
    offset = rng.uniform(-1.4,1.4)
    y,z = play.pivot.fit.displacement(angle-offset,.099)
    wrist = ((3*g+2)%4,y+rng.uniform(-.009,.009),z+rng.uniform(-.006,.006),rng.uniform(-2.,2.))
    place = ((g+1)%4,21240+g)
    for j in range(9):
        key = dict(seed=112401+9*g+j,sign=(1,-1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,LEVELS[g] if j<8 else None,angle,j),place,wrist,offset


class Panel:
    source = source
    calibration = staticmethod(centered.calibration)

    def __init__(self,use_center):
        self.root = ROOT/('center' if use_center else 'old')
        self.study = centered if use_center else desk

    def path(self,g):
        return self.root/f'part-{g}.json.gz'

    @contextmanager
    def setup(self):
        with (self.study.setup(),patch.object(prior.clocks,'AGES',AGES),
              patch.object(tools,'TOOLS',tuple(BLADES)),patch.object(tools.blades,'BLADES',BLADES),
              patch.multiple(play,ROOT=self.root,offers=offers)):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    for flag in (False,True):
        with Panel(flag).setup():
            play.generate(g)
