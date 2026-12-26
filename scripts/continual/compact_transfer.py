"""CL1238. New optical, rebound and body combinations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import frame_play as prior
from .response_return import Memory
from .frame_play import play,desk,camera_carry,player,changing_clock

ROOT = Path('artifacts/cl1238_compact_transfer')
ROLES = ('updating','startup','compact','reference')
LEVEL = (.695,.805)
ANGLES = ((4.6,-3.6),(-3.7,5.2),(-5.4,3.1),(3.9,-4.8))
TILT = (-3.8,3.1,-2.9,4.3)
WRIST = (38,53,32,49)
SIDE = ((36,51),(48,33),(54,39),(43,57))
ROLL = (-4.2,5.3,6.1,-5.5)
TOOLS = dict(a=[(11.8,2.3,.46),(31.,6.5,.24)],b=[(14.2,3.3,.49),(27.,4.7,.23)],
             c=[(9.6,2.1,.52),(26.,5.8,.22)],d=[(15.2,2.8,.46),(32.,5.1,.29)])
HEIGHTS = ((303,242,315,259,289,238,310,261,290),(249,308,278,231,312,257,285,240,262),
           (245,306,232,299,268,317,275,252,278),(312,240,302,244,310,274,228,267,315))


class Calibration(Memory):
    def __init__(self,role):
        super().__init__('startup' if role=='startup' else 'guided')
        self.revision = role


def path(g):
    return ROOT/f'part-{g}.json.gz'


def level(g,j):
    if j==8:
        return None
    return LEVEL[(g%2) ^ int(2<=j<=4)]


def offers(g):
    rng = np.random.default_rng(1238000+g)
    offset = rng.uniform(-1.25,1.25)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+3)%4,y+dy,z+dz,pitch)
        key = dict(seed=123801+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((5-g)%4,22380+g),wrist,offset


@contextmanager
def setup(g):
    scene = play.sim.play.desk
    class Drop(scene.World):
        def __init__(self,rig,seed,kind):
            super().__init__(rig,seed,kind)
            j = seed-123801-9*g
            assert 0<=j<=8
            self.start[2] = HEIGHTS[g][j]*.001
            self.ball[:] = self.start
            self.velocity[1] += (.04,-.046,.036,-.042)[g]*(-1 if 3<=j<=5 else 1)
    with (patch.multiple(prior,ANGLES=ANGLES,TILT=TILT,WRIST=WRIST,SIDE=SIDE,ROLL=ROLL,
                         TOOLS=TOOLS,HEIGHTS=HEIGHTS), prior.setup(g)):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,opposite=False,useOpening=False)
                if header and header.get('commands'):
                    header = dict(header,clockFit='compact',modeField='recent',blend='fresh',
                                  revision=learner.revision)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with (patch.object(scene,'World',Drop),patch.multiple(play,offers=offers,ROOT=ROOT,
              ROLES=ROLES,Calibration=Calibration,SCRIPT='compact_transfer',episode=episode)):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
