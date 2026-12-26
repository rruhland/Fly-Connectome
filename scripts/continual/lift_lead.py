"""CL1209. Matched speed timing and full timing treatments."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import frame_play as prior
from .frame_play import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1209_lift_lead')
ROLES = ('speed','both','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('startup' if role=='startup' else 'guided')
        self.both = role=='both'


@contextmanager
def setup(g):
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,both=learner.both)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='lift_lead',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
