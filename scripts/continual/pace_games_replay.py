"""CL930. Reissue and independently replay every unique native trajectory."""
import sys
from unittest.mock import patch

from . import stroke_replication_replay as witness, pace_games as run
from .pace_games import ROOT, ROLES, DECK


def play(i):
    return ROOT/ROLES[i]/f'live-{i}.json.gz'


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(witness, ROOT=ROOT, ROLES=ROLES, DECK=DECK, run=run):
        witness.replay(int(sys.argv[1]))
