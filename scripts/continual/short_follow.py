"""CL1339. Recheck the first-response player under weak rebounds."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import lift_choice as prior, energy_play as previous
from .energy_play import (play,player,desk,camera_carry,changing_clock,INITIAL,weights,ROLES,
                          FIRST,LEVEL,HEIGHTS,ANGLES,level,offers,spin)

ROOT = Path('artifacts/cl1339_short_follow')
MODE = 'initial'


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with (patch.multiple(prior.prior,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,spin=spin,
                         offers=offers,LEVEL=LEVEL),
          patch.multiple(prior,MODE=MODE,ROOT=ROOT),prior.setup(g),
          patch.object(play,'SCRIPT','short_follow')):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(g):
        play.generate(g)
