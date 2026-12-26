"""CL1241. Transfer only the signed response of a previously observed arm."""
from contextlib import contextmanager
from io import StringIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import arm_profile as arm, compact_transfer as prior
from .compact_transfer import play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level

ROOT = Path('artifacts/cl1241_personal_start')
ROLES = ('mean','posterior','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def learned():
    model = arm.Profile()
    for key,tape in arm.logs.read(StringIO(arm.logs.recorded())):
        model.follow(tape)
    assert len(model.past)==18
    return model.save()


class Memory(prior.Calibration):
    def __init__(self,role):
        super().__init__('startup' if role=='startup' else 'reference')
        self.revision = 'reference'
        self.personal = role


@contextmanager
def setup(g):
    profile = learned()
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    response = header['response']
                    assert response==json.loads(arm.PRIOR.read_text())['broad']
                    covariance = profile['P'] if learner.personal=='posterior' else response['P']
                    header = dict(header,response=dict(mean=profile['mean'],P=covariance))
                return engine(header,sample)
            with inner(send,g,item,last,learner) as result:
                yield result
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
