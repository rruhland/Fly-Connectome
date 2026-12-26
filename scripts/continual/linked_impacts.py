"""CL1166. Learn joint response and apply it across two upcoming contacts."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import short_margin as panel
from .short_margin import play,desk

ROOT = Path('artifacts/cl1166_linked_impacts')
ROLES = ('linked','initial')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__('startup' if role=='initial' else 'wide')


@contextmanager
def setup(g):
    with panel.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,SCRIPT='linked_impacts'):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
