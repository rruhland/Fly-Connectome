"""CL1169. Remove vision or body learning separately on the wider grip controller."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import mount_reserve as prior
from .mount_reserve import play,desk

ROOT = Path('artifacts/cl1169_grip_learning')
ROLES = ('anchor','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('grip')
        if role=='anchor':
            self.role = 'anchor'
        elif role=='startup':
            self.method = 'startup'
        else:
            raise ValueError(role)


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
