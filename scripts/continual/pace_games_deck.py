"""CL930. Reserve fresh launches after training the new movement."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path('artifacts/cl930_pace_games')
RESERVE = ROOT.parent/'tt2429_cl930_roster'
DECK = RESERVE/'allocation.json'


def allocate():
    from . import fresh_revision as fresh
    with patch.multiple(fresh, ROOT=ROOT, RESERVE=RESERVE, ALLOCATION=DECK, SEED=31993000):
        fresh.allocate()


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    allocate()
