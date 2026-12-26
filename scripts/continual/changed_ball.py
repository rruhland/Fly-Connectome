"""CL1128. Optical response memories under unannounced changes and returns."""
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
from . import restart_law as old
from .restart_law import prior,play,Panel,desk,transfer
from .optical_recall_kernel import Recall

ROOT = Path('artifacts/cl1128_changed_ball')
ROLES = ('recall','mean','latest','shared')
SOURCES = (0,5,6,3)
OTHER = (.81,.58,.63,.78)
NOISE = .02


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    series = desk if SOURCES[g]<4 else transfer
    for (key,level,angle,j),place,wrist,offset in series.offers(g):
        key = dict(key,seed=112801+9*g+j)
        yield (key,OTHER[g] if 1<=j<=4 else level,angle,j),place,wrist,offset


class Memory(prior.Memory):
    def __init__(self,role,initial):
        super().__init__('carry')
        self.method_law = role
        self.response_law = Recall(initial,NOISE)

    def predict(self):
        model = self.response_law
        return dict(shared=model.values[0],latest=model.values[-1],
                    mean=mean(model.values),recall=model.predict())[self.method_law]


@contextmanager
def episode(engine,g,item,last,learner):
    ratio = learner.predict()
    receipt = None
    def send(header,sample):
        nonlocal receipt
        if header and not header.get('pause'):
            header = dict(header,opticalPrior=ratio)
        out = engine(header,sample)
        if sample is not None and receipt is None:
            receipt = out['effect']['ratio']
        return out
    with prior.episode(send,g,item,last,learner) as (initial,act,worlds):
        initial.update(optical_prior=ratio)
        yield initial,act,worlds
    if receipt is not None and learner.method_law!='shared':
        learner.response_law.observe(receipt)


@contextmanager
def setup(g):
    def create(role):
        key = 'population' if role=='shared' else 'local'
        return Memory(role,old.restore(SOURCES[g],key))
    branch = desk if SOURCES[g]<4 else Panel(False)
    with (branch.setup(),patch.multiple(play,ROOT=ROOT,SCRIPT='changed_ball',ROLES=ROLES,
                                          Calibration=create,episode=episode,offers=offers)):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
