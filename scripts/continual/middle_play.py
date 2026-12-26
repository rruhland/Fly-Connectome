"""CL1227. New installations and an intermediate changing response."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import frame_play as prior
from .response_return import Memory
from .frame_play import play,desk,camera_carry,player,changing_clock

ROOT = Path('artifacts/cl1227_middle_play')
ROLES = ('carry','startup','guided')
ANGLES = ((-3.8,4.4),(4.2,-3.1),(2.6,-5.2),(-4.1,3.4))
TILT = (2.6,-3.2,3.7,-2.4)
WRIST = (48,39,54,33)
SIDE = tuple((x,x) for x in (42,55,36,49))
ROLL = (3.8,-5.2,-4.3,5.1)
TOOLS = dict(a=[(13.,2.7,.45),(32.,5.7,.26)],b=[(10.,2.2,.49),(25.,4.4,.26)],
             c=[(16.,3.3,.52),(34.,6.1,.19)],d=[(11.,2.,.48),(28.,5.3,.25)])
HEIGHTS = ((242,302,276,315,236,265,295,231,300),(304,249,313,244,282,237,266,302,250),
           (312,247,233,299,269,304,241,281,287),(262,234,299,238,304,292,315,247,274))


def path(g):
    return ROOT/f'part-{g}.json.gz'


def level(g,j):
    if j==8:
        return None
    return (.66,.76)[(g%2) ^ int(2<=j<=4)]


def offers(g):
    rng = np.random.default_rng(1227000+g)
    offset = rng.uniform(-1.25,1.25)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=122701+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((4-g)%4,22270+g),wrist,offset


@contextmanager
def setup(g):
    scene = play.sim.play.desk
    class Drop(scene.World):
        def __init__(self,rig,seed,kind):
            super().__init__(rig,seed,kind)
            j = seed-122701-9*g
            assert 0<=j<=8
            self.start[2] = HEIGHTS[g][j]*.001
            self.ball[:] = self.start
            self.velocity[1] += (-.045,.04,-.05,.035)[g]*(-1 if 3<=j<=5 else 1)
    with (patch.multiple(prior,ANGLES=ANGLES,TILT=TILT,WRIST=WRIST,SIDE=SIDE,ROLL=ROLL,
                         TOOLS=TOOLS,HEIGHTS=HEIGHTS), prior.setup(g)):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,opposite=False,useOpening=learner.use_opening)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with (patch.object(scene,'World',Drop),patch.multiple(play,offers=offers,ROOT=ROOT,
              ROLES=ROLES,Calibration=Memory,SCRIPT='response_return',episode=episode)):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
