"""CL1253. Compare extra experience with learning from ordinary play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import frame_play as prior
import json
from . import clip_play
from .optical_recall_kernel import Recall
from .frame_play import play,desk,camera_carry,player,changing_clock

ROOT = Path('artifacts/cl1253_drop_start')
ROLES = ('balanced','static','online','matched','wrong')
BANK = ROOT.parent/'cl1232_response_blend/optics.json'
LEVEL = (.675,.775)
ANGLES = ((-4.2,3.3),(4.9,-4.5),(-3.7,4.7),(3.8,-3.1))
TILT = (-3.3,3.7,-3.4,3.3)
WRIST = (47,36,54,39)
SIDE = ((52,37),(39,53),(44,35),(34,49))
ROLL = (4.7,-4.1,5.6,-5.4)
TOOLS = dict(a=[(14.3,2.6,.43),(30.,6.1,.26)],b=[(11.5,2.2,.51),(29.,4.9,.27)],
             c=[(15.4,3.1,.51),(32.,6.2,.22)],d=[(11.3,2.2,.44),(27.,5.2,.26)])
HEIGHTS = ((246,295,261,307,231,282,312,238,272),(308,260,233,286,297,254,248,313,291),
           (269,313,245,303,257,285,239,304,275),(294,252,305,235,286,269,314,242,296))


def seeds(g):
    average = sum(json.loads(BANK.read_text())['mu'])/2
    clips = json.loads(clip_play.SOURCE.read_text())['clips']
    i = (1,0,2,3)[g]
    return dict(balanced=average,static=average,online=clip_play.clip_transfer.PRIOR,
                matched=clips[i],wrong=clips[i^1])


def path(g):
    return ROOT/f'part-{g}.json.gz'


def level(g,j):
    if j==8:
        return None
    return LEVEL[(g in (0,3)) ^ int(2<=j<=4)]


def offers(g):
    rng = np.random.default_rng(1253000+g)
    offset = rng.uniform(-1.25,1.25)
    dy,dz,pitch = rng.uniform(-.009,.009),rng.uniform(-.007,.007),rng.uniform(-1.8,1.8)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+1)%4,y+dy,z+dz,pitch)
        key = dict(seed=125301+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((6-g)%4,22530+g),wrist,offset


@contextmanager
def setup(g):
    initial = seeds(g)
    class Calibration(clip_play.prior.Calibration):
        def __init__(self,role):
            super().__init__('reference')
            self.method_law = 'shared' if role=='static' else 'recall'
            self.response_law = Recall(initial[role],.02)

    scene = play.sim.play.desk
    class Drop(scene.World):
        def __init__(self,rig,seed,kind):
            super().__init__(rig,seed,kind)
            j = seed-125301-9*g
            assert 0<=j<=8
            self.start[2] = HEIGHTS[g][j]*.001
            self.ball[:] = self.start
            self.velocity[1] += (-.037,.046,-.045,.040)[g]*(-1 if 3<=j<=5 else 1)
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
