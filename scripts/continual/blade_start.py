"""CL1150. Replay CL1142 light with instantaneous blade leveling."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import blade_roll_play as player
from .blade_roll_play import play,desk
from .learn_vertical import source

ROOT = Path('artifacts/cl1150_first_view')
ROLES = ('blade',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with player.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=source.offers,episode=player.observe):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
