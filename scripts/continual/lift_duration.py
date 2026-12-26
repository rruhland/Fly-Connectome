"""CL1223. Change the duration of requested lift only on short forecasts."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import response_return as prior
from .response_return import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1223_lift_duration')
ROLES = ('long','confirmed')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.duration = role


@contextmanager
def setup(g):
    with prior.setup(g,False):
        inner = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            def send(header,sample):
                if header and header.get('commands'):
                    header = dict(header,duration=learner.duration)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='lift_duration',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
