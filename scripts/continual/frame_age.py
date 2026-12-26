"""CL1178. Reduce only the age of both simulated camera exposures."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import soft_mount as panel
from .soft_mount import play,desk

ROOT = Path('artifacts/cl1178_frame_age')
ROLES = ('drive','wide')
age = panel.age
wrist = panel.WRIST


def earlier(ms):
    return max(25,ms-20)


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.drive = role=='drive'


@contextmanager
def setup(g):
    with patch.multiple(panel,age=lambda g,j:earlier(age(g,j)),WRIST=tuple(map(earlier,wrist))),panel.setup(g):
        original = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,drive=learner.drive)
                return engine(header,sample)
            with original(send,g,item,last,learner) as out:
                yield out
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='frame_age',Calibration=Memory,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
