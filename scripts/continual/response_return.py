"""CL1219. Pair stable and changed rebounds at identical installations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import frame_play as prior
from .frame_play import play,desk,camera_carry,player,changing_clock

ROOT = Path('artifacts/cl1219_response_return')
ROLES = ('carry','startup','guided')
ANGLES = ((3.3,-4.6),(-4.7,2.9),(-2.3,5.1),(5.2,-3.5))
TILT = (-3.5,3.3,-2.8,2.1)
WRIST = (55,35,52,37)
SIDE = tuple((x,x) for x in (33,53,45,58))
ROLL = (-4.5,5.5,-6.,4.)
TOOLS = dict(a=[(12.,2.6,.48),(31.,5.4,.22)],b=[(11.,2.,.52),(26.,4.3,.23)],
             c=[(15.,3.4,.50),(36.,6.2,.21)],d=[(10.,1.9,.49),(30.,5.7,.24)])
HEIGHTS = ((277,227,311,237,298,242,313,259,285),(236,315,251,312,276,306,225,283,290),
           (305,245,279,307,232,311,274,238,300),(314,242,302,228,317,269,249,308,241))


def path(g):
    return ROOT/f'part-{g}.json.gz'


def level(g,j,stable):
    if j==8:
        return None
    return (.57,.76)[(g%2) ^ int(not stable and 2<=j<=4)]


def offers(g,stable):
    rng = np.random.default_rng(1219000+g)
    offset = rng.uniform(-1.25,1.25)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=121901+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j,stable),angle,j),((3-g)%4,22190+g),wrist,offset


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('startup' if role=='startup' else 'guided')
        self.use_opening = role!='guided'


@contextmanager
def setup(g,stable):
    scene = play.sim.play.desk
    class Drop(scene.World):
        def __init__(self,rig,seed,kind):
            super().__init__(rig,seed,kind)
            j = seed-121901-9*g
            assert 0<=j<=8
            self.start[2] = HEIGHTS[g][j]*.001
            self.ball[:] = self.start
            self.velocity[1] += (.04,-.05,.045,-.035)[g]*(-1 if 3<=j<=5 else 1)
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
        with (patch.object(scene,'World',Drop),
              patch.multiple(play,offers=lambda group:offers(group,stable),
                             ROOT=ROOT/('stable' if stable else 'switch'),ROLES=ROLES,
                             Calibration=Memory,SCRIPT='response_return',episode=episode)):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    assert 0<=slot<8
    with setup(slot%4,slot>=4):
        play.generate(slot%4)
