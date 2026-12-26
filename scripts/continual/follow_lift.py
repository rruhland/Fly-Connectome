"""CL1121. A following speed using the existing Ready measurement."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import drifting_desk as desk, mode_play
from .drifting_desk import play,prior,source

ROOT = Path('artifacts/cl1121_follow_lift')
ROLES = ('measured','rigid')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.mode = role


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and not header.get('pause'):
            response = mode_play.kernel(learner.response) if learner.mode=='measured' else [0.]*30
            header = dict(header,law='carry',following=response)
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (desk.setup(),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='follow_lift',
                                      Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
