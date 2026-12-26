"""CL1152. Isolate continual joint response learning on a changing installation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import roll_grip as prior
from .roll_grip import play,desk

ROOT = Path('artifacts/cl1152_level_transfer')
ROLES = ('startup','generic')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('blade')
        self.method = role


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
