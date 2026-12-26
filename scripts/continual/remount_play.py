"""CL1170. Independent changes of grip, release direction and side camera age."""
from contextlib import contextmanager,nullcontext
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import grip_learning as control,changing_clock
from .short_margin import previous,play,desk,prior

ROOT = Path('artifacts/cl1170_grip_switch')
ROLES = ('grip','wide','anchor','startup')
ANGLES = ((-5.9,4.2),(5.4,-5.8),(-4.1,6.1),(6.2,-4.9))
WRIST = (49,37,57,43)
TOOLS = dict(a=[(12.,2.8,.46),(29.,4.8,.23)],b=[(17.,4.2,.49),(37.,7.7,.19)],
             c=[(13.,2.4,.54),(26.,6.1,.22)],d=[(16.,3.4,.41),(33.,7.4,.25)])
LEVEL = (.54,.61,.71,.79)
ORDER = ('0231','1320','2013','3102')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def age(g,j):
    return ((36,55),(51,34),(44,60),(57,39))[g][int(1<=j<=4)]


def bias(g,j):
    return (-.045,.055,.070,-.060)[g]*(-1 if 2<=j<=6 else 1)


def height(g,j):
    return .225 if (j+g)%2==0 else .265


def offers(g):
    rng = np.random.default_rng(1170000+g)
    offset = rng.uniform(-1.2,1.2)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.101)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=117001+9*g+j,sign=(1,-1,1,-1)[g],flex=True,
                   mode='slow' if g in (1,2) else 'roll',swap=False)
        level = None if j==8 else LEVEL[int(ORDER[g][j//2])]
        yield (key,level,angle,j),((3-g)%4,21700+g),wrist,offset


class Memory(control.prior.Memory):
    def __init__(self,role):
        super().__init__('grip')
        self.room = role!='wide'
        if role=='anchor':
            self.role = 'anchor'
        if role=='startup':
            self.method = 'startup'


@contextmanager
def setup(g):
    scene = play.sim.play.desk
    with previous.setup(g):
        original = play.view
        @contextmanager
        def view(group,key,*args):
            j = key['seed']-117001-9*g
            assert group==g and 0<=j<=8
            with original(group,key,*args):
                sensor = play.sim.motor.prior
                build = sensor.rig_for
                def rig_for(*args):
                    rig,camera = build(*args)
                    return rig,replace(camera,age=age(g,j)*.001)
                with patch.object(sensor,'rig_for',rig_for):
                    yield
        class Drop(scene.World):
            def __init__(self,rig,seed,kind):
                super().__init__(rig,seed,kind)
                j = seed-117001-9*g
                assert 0<=j<=8
                self.start[2] = height(g,j)
                self.ball[:] = self.start
                self.velocity[1] += .065+bias(g,j)
        with (patch.object(changing_clock,'sensor_shift',lambda shift:nullcontext()),
              patch.object(scene,'World',Drop),patch.object(prior,'shift',lambda g,j:(-5.,6.,-7.,4.)[g]),
              patch.object(prior.old.prior.clocks,'AGES',WRIST),
              patch.object(prior.old.tools.blades,'BLADES',TOOLS),
              patch.multiple(play,ROOT=ROOT,ROLES=ROLES,view=view,offers=offers,Calibration=Memory,
                             SCRIPT='remount_play')):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
