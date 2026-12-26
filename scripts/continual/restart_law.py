"""CL1126. Carry one public rebound statistic through an independent startup."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

from . import setup_transfer as transfer
from .setup_transfer import play,prior,desk,Panel

ROOT = Path('artifacts/cl1126_restart_law')
ROLES = ('local','cold','other','population')


def path(i):
    return ROOT/f'part-{i}.json.gz'


def source(i):
    return desk.path(i) if i<4 else Panel(False).path(i-4)


def lesson(trace):
    return next((t['effect']['ratio'] for t in trace if t['effect']['ratio'] is not None),None)


@lru_cache
def archive():
    def prior_ratio(i):
        rows = play.sim.play.read(source(i))
        values = [lesson(r['trace']) for r in rows if r['role']=='carry']
        return mean(x for x in values if x is not None)
    return tuple(map(prior_ratio,range(8)))


def restore(i,role):
    priors = archive()
    return dict(local=priors[i],cold=None,other=priors[(i+1)%8],
                population=mean(v for k,v in enumerate(priors) if k!=i))[role]


def offers(i):
    series = desk if i<4 else transfer
    for item,place,wrist,offset in series.offers(i%4):
        key,level,angle,j = item
        if j>2:
            break
        key = dict(key,seed=112601+3*i+j)
        yield (key,level if j<2 else None,angle,j),place,wrist,offset


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.cache_mode = role


@contextmanager
def setup(i):
    @contextmanager
    def episode(engine,g,item,last,learner):
        def send(header,sample):
            if header and header.get('commands'):
                header = dict(header,restore=restore(i,learner.cache_mode))
            return engine(header,sample)
        with prior.episode(send,g,item,last,learner) as out:
            yield out
    branch = desk if i<4 else Panel(False)
    with (branch.setup(),patch.multiple(play,ROOT=ROOT,SCRIPT='restart_law',ROLES=ROLES,episode=episode,
                                      Calibration=Memory,path=lambda g:path(i),offers=lambda g:offers(i))):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    for i in (slot,slot+4):
        with setup(i):
            play.generate(slot)
