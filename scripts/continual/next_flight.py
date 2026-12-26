"""CL1399. Public forecast with gradual follow-through and local response learning."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from unittest.mock import patch
from . import local_rooms as fresh
from .local_rooms import local

ROOT = Path('artifacts/cl1399_next_flight')
GROUPS = ('repeat','fresh')


@contextmanager
def setup(g):
    with local.setup(g),patch.object(local.player.play,'SCRIPT','next_flight'):
        yield


@contextmanager
def setting(group,mode):
    assert group in GROUPS and mode in fresh.MODES
    with (fresh.roster() if group=='fresh' else nullcontext(),
          local.setting(mode) as player,patch.multiple(player,ROOT=ROOT/group,setup=setup)):
        yield player


if __name__=='__main__':
    slot = int(sys.argv[1])
    g = slot%4
    with setting(GROUPS[slot//4%2],fresh.MODES[slot//8]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
