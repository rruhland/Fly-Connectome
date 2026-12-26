"""CL1265. Test early preparation in play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import drop_start as prior
from .drop_start import play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level

ROOT = Path('artifacts/cl1265_approach_play')
ROLES = ('approach','reverse','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with prior.setup(g):
        initial = play.Calibration
        class Calibration(initial):
            def __init__(self,k):
                super().__init__('balanced')
                self.edge = k
                if k=='startup':
                    self.method = 'startup'

        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,edge=learner.edge)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as out:
                yield out
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Calibration,SCRIPT='approach_play',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
