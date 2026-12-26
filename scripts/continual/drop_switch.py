"""CL1159. Independently change how the ball is released on a fresh installation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import pose_budget as previous
from .pose_budget import play,prior,desk

ROOT = Path('artifacts/cl1159_drop_switch')
ROLES = ('narrow','wide','both','startup')
AGES = (42,55,34,50)
BLADES = dict(a=[(14.,3.4,.39),(29.,5.9,.25)],b=[(12.,2.7,.58),(30.,6.3,.17)],
              c=[(18.,3.8,.46),(38.,7.6,.22)],d=[(11.,2.1,.49),(24.,6.9,.23)])


def path(g):
    return ROOT/f'part-{g}.json.gz'


def bias(g,j):
    return (.065,-.080,-.055,.070)[g]*(-1 if 3<=j<=5 else 1)


def shift(g,j):
    return ((-7.,9.),(8.,-6.),(6.,-9.),(-9.,5.))[g][int(2<=j<=6)]


def offers(g):
    rng = np.random.default_rng(1159000+g)
    offset = rng.uniform(-1.3,1.3)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    place = ((g+1)%4,21590+g)
    before,after = ((.78,.64),(.66,.78),(.63,.81),(.77,.65))[g]
    for j in range(9):
        angle = ((-4.2,3.5),(3.6,-4.4),(-2.7,4.1),(4.4,-2.9))[g][int(4<=j<=6)]
        y,z = play.pivot.fit.displacement(angle-offset,.103)
        wrist = ((2-g)%4,y+dy,z+dz,pitch)
        key = dict(seed=115901+9*g+j,sign=(1,-1,-1,1)[g],flex=True,
                   mode='slow' if g in (1,3) else 'roll',swap=False)
        level = None if j==8 else after if 1<=j<=4 else before
        yield (key,level,angle,j),place,wrist,offset


class Memory(previous.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.adapt_release = role in ('both','startup')
        if role=='startup':
            self.method = 'startup'


@contextmanager
def setup(g):
    scene = play.sim.play.desk
    with previous.setup(g):
        class Drop(scene.World):
            def __init__(self,rig,seed,kind):
                super().__init__(rig,seed,kind)
                j = seed-115901-9*g
                assert 0<=j<=8
                # Replace the inherited CL1096 drift while leaving toss noise intact.
                self.velocity[1] += .065+bias(g,j)
        with (patch.object(scene,'World',Drop),patch.object(prior,'shift',shift),
              patch.object(prior.old.prior.clocks,'AGES',AGES),
              patch.object(prior.old.tools.blades,'BLADES',BLADES),
              patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers,Calibration=Memory)):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
