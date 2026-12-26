"""CL1155. Separate camera-based grip and incoming velocity memories at Ready."""
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

from . import roll_grip as prior
from .roll_grip import play,desk

ROOT = Path('artifacts/cl1155_pose_room')
ROLES = ('mount','release')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('blade')
        self.adapt_release = role=='release'
        self.slope = json.loads(play.PRIOR.read_text())['slope']
        self.incoming = []

    def update(self,x,cue,lesson,origin):
        super().update(x,cue,lesson,origin)
        if lesson['incoming'] is not None:
            self.incoming.append(lesson['incoming'])

    def shift(self):
        if not self.incoming or not self.adapt_release:
            return 0.
        return mean(self.incoming)/self.slope


@contextmanager
def episode(engine,g,item,last,learner):
    shift = learner.shift()
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,releaseShift=shift)
        return engine(header,sample)
    with prior.episode(send,g,item,last,learner) as out:
        out[0]['release_shift'] = shift
        yield out


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='pose_room',
                                      Calibration=Memory,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
