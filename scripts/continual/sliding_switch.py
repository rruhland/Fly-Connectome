"""CL1296. A single short-flight skill and an unannounced exchange."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import sliding_drop as prior, sliding_fit as fit
from .sliding_drop import play,player,desk,camera_carry,changing_clock

ROOT = Path('artifacts/cl1296_sliding_switch')
FIRST = 129601
ROLES = ('online','constant','broad')
LEVEL = (.555,.715)
HEIGHTS = ((254,274,241,259,252,285,241,269,225),(256,236,284,268,239,253,277,265,241),
           (275,252,268,233,278,246,280,255,258),(267,278,229,258,269,243,254,277,231))
ANGLES = ((-3.1,4.3),(3.8,-4.4),(-3.9,4.1),(4.1,-3.8))
INITIAL = .55


def path(g):
    return ROOT/f'part-{g}.json.gz'


def level(g,j):
    return None if j==8 else LEVEL[(g in (1,2))^int(2<=j<=4)]


def spin(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1296000+seed)
    return np.array([(1 if g==2 or j in (3,6) else -1)*rng.uniform(13.,28.),
                     rng.uniform(-5.,5.),rng.uniform(-4.,4.)])


def offers(g):
    rng = np.random.default_rng(1296000+g)
    offset = rng.uniform(-1.1,1.1)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.5,1.5)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((7-g)%4,22960+g),wrist,offset


def weights():
    return np.mean([r['w'] for r in json.loads(fit.BANK.read_text())['folds']],axis=0).tolist()


@contextmanager
def setup(g):
    w = weights()
    with (patch.multiple(prior,FIRST=FIRST,HEIGHTS=HEIGHTS,spin=spin,offers=offers),
          patch.object(prior.prior,'ANGLES',ANGLES),prior.setup(g)):
        base = play.Calibration
        class Memory(base):
            def __init__(self,name):
                super().__init__('online')
                self.short = name!='broad'
                if self.short:
                    self.response_law = prior.prior.Recall(INITIAL,.02)
                if name=='constant':
                    self.method_law = 'shared'
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,weightsShort=w if learner.short else None)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode,SCRIPT='sliding_switch'):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
