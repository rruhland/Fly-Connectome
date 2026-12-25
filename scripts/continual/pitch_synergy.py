"""CL1088. Use a table-trained covariance for bouncing."""
from contextlib import contextmanager
from pathlib import Path
import sys
import json
import numpy as np
from unittest.mock import patch
from . import short_desk as panel
from .short_desk import prior,play,source

ROOT = Path('artifacts/cl1088_pitch_synergy')
ROLES = ('table','pooled')


TABLE = Path('artifacts/cl1075_table_reach/results.json')


def fit(goals):
    x = np.asarray(goals)
    v = np.diff(x,axis=1,prepend=np.zeros_like(x[:,:1])).reshape(-1,3)
    norm = np.linalg.norm(v,axis=0)
    if not np.all(norm>0):
        raise ValueError('Missing joint activity')
    C = (v/norm).T@(v/norm)
    pooled = np.full_like(C,C[np.triu_indices(3,1)].mean())
    np.fill_diagonal(pooled,1.)
    return dict(table=C.tolist(),pooled=pooled.tolist())


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.coordination = fit(json.loads(TABLE.read_text())['goals'])[role]


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,law='early',coordination=learner.coordination)
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (panel.setup(),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='pitch_synergy',
                                       Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
