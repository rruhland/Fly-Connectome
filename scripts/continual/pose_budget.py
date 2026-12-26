"""CL1157. Isolate dropper learning and simulated preparation range."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import pose_room as old
from .pose_room import play,desk,prior

ROOT = Path('artifacts/cl1157_pose_budget')
ROLES = ('narrow','wide','both')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(old.Memory):
    def __init__(self,role):
        super().__init__('mount' if role=='wide' else 'release')
        self.room = role!='narrow'


@contextmanager
def episode(engine,g,item,last,learner):
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,room=learner.room)
        return engine(header,sample)
    with old.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='pose_budget',
                                      Calibration=Memory,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
