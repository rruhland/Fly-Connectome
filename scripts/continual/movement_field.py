"""CL1229. One learned joint update at a time in the CL1227 rooms."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import middle_play as prior
from .middle_play import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1229_movement_field')
ROLES = ('recent','pooled','static','unweighted')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__("guided")
        self.modeField = role


@contextmanager
def setup(g):
    with prior.setup(g):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,modeField=learner.modeField)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='movement_field',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
