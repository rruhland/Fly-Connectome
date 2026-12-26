"""CL1175. Longer-lived paddle movement under independent grip and camera shifts."""
from contextlib import contextmanager,nullcontext
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import grip_learning as control,changing_clock
from .short_margin import previous,play,desk,prior

ROOT = Path('artifacts/cl1175_soft_mount')
ROLES = ('wide','anchor','startup')
ANGLES = ((4.4,-5.2),(-4.8,5.4),(5.7,-4.3),(-5.5,4.5))
WRIST = (56,41,32,60)
TOOLS = dict(a=[(9.,1.7,.55),(26.,5.1,.2)],b=[(12.,2.4,.47),(33.,6.8,.29)],
             c=[(8.,1.4,.53),(21.,4.8,.16)],d=[(15.,2.1,.51),(38.,7.0,.24)])
LEVEL = (.54,.61,.71,.79)
ORDER = ('2031','3120','2130','3021')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def age(g,j):
    return ((58,42),(38,57),(49,33),(35,54))[g][int(1<=j<=4)]


def bias(g,j):
    return (.045,-.065,.050,-.040)[g]*(-1 if 2<=j<=6 else 1)


def height(g,j):
    return .252 if (j+g)%2==0 else .224


def offers(g):
    rng = np.random.default_rng(1175000+g)
    offset = rng.uniform(-1.2,1.2)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.101)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=117501+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        level = None if j==8 else LEVEL[int(ORDER[g][j//2])]
        yield (key,level,angle,j),((1-g)%4,21750+g),wrist,offset


class Memory(control.prior.Memory):
    def __init__(self,role):
        super().__init__('grip')
        self.room = False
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
            j = key['seed']-117501-9*g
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
                j = seed-117501-9*g
                assert 0<=j<=8
                self.start[2] = height(g,j)
                self.ball[:] = self.start
                self.velocity[1] += .065+bias(g,j)
        with (patch.object(changing_clock,'sensor_shift',lambda shift:nullcontext()),
              patch.object(scene,'World',Drop),patch.object(prior,'shift',lambda g,j:(6.,-5.,4.,-7.)[g]),
              patch.object(prior.old.prior.clocks,'AGES',WRIST),
              patch.object(prior.old.tools.blades,'BLADES',TOOLS),
              patch.multiple(play,ROOT=ROOT,ROLES=ROLES,view=view,offers=offers,Calibration=Memory,
                             SCRIPT='remount_play')):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
