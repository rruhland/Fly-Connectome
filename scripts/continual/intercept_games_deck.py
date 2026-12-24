"""CL909. Reserve fresh launches after training the new movement."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path('artifacts/cl909_intercept_games')
RESERVE = ROOT.parent/'tt2427_cl909_roster'
DECK = RESERVE/'allocation.json'


def allocate():
    from . import fresh_revision as fresh
    with patch.multiple(fresh, ROOT=ROOT, RESERVE=RESERVE, ALLOCATION=DECK, SEED=31990900):
        fresh.allocate()


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    allocate()
