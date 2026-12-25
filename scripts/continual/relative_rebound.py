"""CL1080. A flying ball arrives at a moving blade."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import correlated_writes as calibration
from .unbroken_response import play,source,clocks
from .correlated_writes import prior

ROOT = Path('artifacts/cl1080_relative_rebound')
ROLES = ('local','speed','incoming','displaced','prior')
AGES = (43,67,49,32)
BALL = ('10010110','01011001','11000110','00111001')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(108000+g)
    for (key,level,a,j),place,wrist,offset in prior.offers(g):
        cam = (wrist[0],wrist[1]+rng.uniform(-.005,.005),wrist[2]+rng.uniform(-.005,.005),
               wrist[3]+rng.uniform(-.5,.5))
        key = dict(key,seed=108001+9*g+j)
        level = (.74,.83)[int(BALL[g][j])] if level is not None else None
        yield (key,level,a+rng.uniform(-.30,.30),j),(place[0],place[1]+900),cam,offset


def condition(role,g,model):
    assert role in ROLES
    name = 'displaced' if role=='displaced' else 'local'
    return dict(kernel=calibration.condition(name,g,model)['kernel'],mode=role)


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,flight=condition(learner.variant,g,learner.response))
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (prior.setup(),patch.object(clocks,'AGES',AGES),
          patch.multiple(play,ROOT=ROOT,SCRIPT='relative_rebound',ROLES=ROLES,offers=offers,
                         Calibration=calibration.Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
