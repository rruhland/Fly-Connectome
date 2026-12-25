"""CL1072. Transfer one response observer through preparation, play and idle."""
from contextlib import contextmanager
from pathlib import Path
import json
import sys
from unittest.mock import patch
import numpy as np

from . import blade_sessions as old,position_response as study
from .blade_sessions import play,clocks,source,sim

ROOT = Path('artifacts/cl1072_unbroken_response')
ROLES = ('carry','original','startup','generic')
SCHEDULE = ('AABCCBAA','AADCCDAA','AADCCDAA','AABCCBAA')
SIDE = ('00112230','01122330','00112230','01222330')
AGES = (59,39,28,62)
BALL = ('01101010','10010101','01100110','10011001')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    rng = np.random.default_rng(1072000+g)
    with patch.multiple(source,SCHEDULE=SCHEDULE,SIDE=SIDE):
        for (key,_,a,j),place,wrist,offset in old.base.offers(g):
            key = dict(key,seed=107201+9*g+j,flex=old.TOOLS[g]!='rigid')
            level = None if j==8 else (.74,.83)[int(BALL[g][j])]
            cam = (wrist[0],wrist[1]+rng.uniform(-.004,.004),wrist[2]+rng.uniform(-.004,.004),
                   wrist[3]+rng.uniform(-.45,.45))
            yield (key,level,a+rng.uniform(-.25,.25),j),(place[0],place[1]+4600),cam,offset


class Memory(old.Memory):
    def __init__(self,role):
        super().__init__('nearest')
        self.method = role


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and header.get('commands'):
            data = json.loads(study.corrected.STATE.read_text())
            k = 'cold' if learner.method=='generic' else 'broad'
            header = dict(header,memory=learner.method,response=study.body.prior(data,k))
        return engine(header,sample)
    with old.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (patch.object(clocks,'AGES',AGES),
          patch.multiple(play,ROOT=ROOT,SCRIPT='unbroken_response',ROLES=ROLES,
                         Calibration=Memory,episode=episode,offers=offers)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
