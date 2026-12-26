"""CL1184. Separate calibration, posture and ongoing learning in new rooms."""
from contextlib import contextmanager,nullcontext
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import range_play as extended,ready_span as span,soft_mount as prior
from .soft_mount import previous,play,desk,changing_clock
from .ready_span import camera_carry

ROOT = Path('artifacts/cl1184_mixed_install')
ROLES = ('full','limited','wait','anchor','startup')
ANGLES = ((-5.7,2.4),(2.3,-5.1),(5.1,-3.4),(-1.9,5.8))
WRIST = (34,57,46,28)
SIDE = ((49,29),(27,55),(37,51),(54,32))
TOOLS = dict(a=[(13.,3.1,.53),(29.,5.2,.23)],b=[(9.,1.6,.49),(24.,4.3,.24)],
             c=[(16.,3.2,.46),(37.,6.2,.27)],d=[(11.,2.1,.50),(32.,6.1,.21)])
ORDER = ('3102','2031','3210','2301')
LEVEL = prior.LEVEL
limited = camera_carry.start.infer


def path(g):
    return ROOT/f'part-{g}.json.gz'


def age(g,j):
    return SIDE[g][int(1<=j<5)]


def offers(g):
    rng = np.random.default_rng(1184000+g)
    offset = rng.uniform(-1.25,1.25)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.098)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=118401+9*g+j,sign=(1,-1,1,-1)[g],flex=True,
                   mode='slow' if g in (1,2) else 'roll',swap=False)
        level = None if j==8 else LEVEL[int(ORDER[g][j//2])]
        yield (key,level,angle,j),((2-g)%4,21840+g),wrist,offset


class Memory(span.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.calibration = limited if role=='limited' else extended.infer

    def read(self,x):
        with patch.object(camera_carry.start,'infer',self.calibration):
            return super().read(x)


@contextmanager
def setup(g):
    scene = play.sim.play.desk
    def index(seed):
        j = seed-118401-9*g
        assert 0<=j<=8
        return j
    with previous.setup(g):
        original,inner = play.view,play.episode
        @contextmanager
        def episode(engine,group,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,drive=learner.drive)
                return engine(header,sample)
            with inner(send,group,item,last,learner) as out:
                yield out
        @contextmanager
        def view(group,key,*args):
            assert group==g
            j = index(key['seed'])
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
                j = index(seed)
                self.start[2] = .232 if (g+j)%2 else .259
                self.ball[:] = self.start
                bias = (-.046,.053,-.06,.048)[g]*(-1 if 2<=j<=6 else 1)
                self.velocity[1] += .065+bias
        with (patch.object(changing_clock,'sensor_shift',lambda shift:nullcontext()),
              patch.object(scene,'World',Drop),patch.object(camera_carry,'ORIGINAL',span.episode),
              patch.object(prior.prior,'shift',lambda g,j:(-6.,7.,-4.,5.)[g]),
              patch.object(prior.prior.old.prior.clocks,'AGES',WRIST),
              patch.object(prior.prior.old.tools.blades,'BLADES',TOOLS),
              patch.multiple(play,ROOT=ROOT,ROLES=ROLES,view=view,offers=offers,Calibration=Memory,
                             episode=episode,SCRIPT='mixed_install')):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
