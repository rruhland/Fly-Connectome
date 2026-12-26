"""CL1217. Carry a learned opening movement across drops."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import frame_play as prior
from .frame_play import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1217_learned_opening')
ROLES = ('carry','opposite','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('startup' if role=='startup' else 'guided')
        self.opposite = role=='opposite'


@contextmanager
def setup(g):
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,opposite=learner.opposite)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='learned_opening',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
