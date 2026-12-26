"""CL1330. New development rooms and parallel independent feedback histories."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import sliding_switch as prior, joint_energy as model
from .sliding_switch import play,player,desk,camera_carry,changing_clock,INITIAL,weights

ROOT = Path('artifacts/cl1330_energy_play')
MODES = ('online','original','frozen','pooled')
MODE = 'online'
ROLES = ('online',)
FIRST = 133001
LEVEL = (.54,.61)
HEIGHTS = ((219,253,207,237,259,241,226,205,243),(251,214,232,206,247,236,218,252,207),
           (216,242,248,229,210,252,220,231,210),(254,236,222,251,213,227,206,243,212))
ANGLES = ((-3.5,3.1),(3.3,-3.6),(-3.5,3.6),(3.6,-3.3))


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


def level(g,j):
    return None if j==8 else LEVEL[(g in (0,2))^int(2<=j<=4)]


def spin(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1330000+seed)
    sign = 1 if g in (1,2) and 3<=j<=5 else -1
    return np.r_[sign*rng.uniform(14.,26.),rng.uniform(-5.,5.,2)]


def offers(g):
    rng = np.random.default_rng(1330000+g)
    offset = rng.uniform(-1.1,1.1)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.5,1.5)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((6-g)%4,23300+g),wrist,offset


@contextmanager
def setup(g):
    w = json.loads(model.MODEL.read_text())['w']
    with (patch.multiple(prior,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,spin=spin,
                         offers=offers,ROOT=ROOT/MODE,ROLES=ROLES,LEVEL=LEVEL),prior.setup(g)):
        if MODE=='original':
            yield
            return
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,energy=w,association=MODE)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,SCRIPT='energy_play',episode=episode):
            yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    MODE = MODES[slot//4]
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
