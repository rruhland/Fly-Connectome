"""CL1272. Exercise the unchanged online and frozen players on an altered arm."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import drop_start as prior
from .drop_start import play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level

ROOT = Path('artifacts/cl1272_elbow_play')
ROLES = ('online','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with prior.setup(g):
        initial = play.Calibration
        class Calibration(initial):
            def __init__(self,k):
                super().__init__('balanced')
                if k=='startup':
                    self.method = 'startup'
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Calibration,SCRIPT='elbow_play'):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
