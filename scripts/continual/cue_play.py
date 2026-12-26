"""CL1236. Test transfer of a learned deadline in the CL1232 rooms."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import response_blend as prior
from .response_blend import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1236_cue_play')
ROLES = ('continual','retained','compact')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('fresh')
        self.clockFit = role


@contextmanager
def setup(g):
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,clockFit=learner.clockFit)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='cue_play',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
