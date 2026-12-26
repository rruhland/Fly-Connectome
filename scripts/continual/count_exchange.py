"""CL1206. Continuous learning and startup on the guided CL1199 history."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import frame_play as prior
from .frame_play import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1206_count_exchange')
ROLES = ('balance','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('guided' if role=='balance' else role)


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='count_exchange'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
