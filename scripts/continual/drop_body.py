"""CL1332. Use the same preparations while learning the early response from play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import energy_play as previous
from .energy_play import (FIRST,ROLES,LEVEL,HEIGHTS,play,player,desk,camera_carry,changing_clock,
                          INITIAL,weights,level,spin,offers)

ROOT = Path('artifacts/cl1332_drop_body')
MODES = ('online','frozen')
MODE = 'online'


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with (patch.multiple(previous,MODE=MODE,ROOT=ROOT),previous.setup(g),
          patch.object(play,'SCRIPT','drop_body')):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    MODE = MODES[slot//4]
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(slot%4):
        play.generate(slot%4)
