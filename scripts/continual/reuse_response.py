"""CL1337. Infer joint assignments from ordinary preparation before play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import changing_arm as prior
from .changing_arm import (play,player,desk,camera_carry,changing_clock,INITIAL,weights,
                           ROLES,FIRST,LEVEL,HEIGHTS,level)

ROOT = Path('artifacts/cl1337_reuse_response')
MODE = 'online'


def path(g):
    return ROOT/MODE/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    with (patch.multiple(prior,MODE=MODE,ROOT=ROOT),prior.setup(g),
          patch.object(play,'SCRIPT','reuse_response')):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    (ROOT/MODE).mkdir(exist_ok=True)
    with setup(g):
        play.generate(g)
