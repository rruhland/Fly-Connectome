"""CL905. Reserve fresh launches and exclude them from later studies."""
from pathlib import Path
from unittest.mock import patch
import sys

ROOT=Path('artifacts/cl905_visual_prediction')
RESERVE=ROOT.parent/'tt2426_cl905_roster'
DECK=RESERVE/'allocation.json'


def allocate():
    from . import fresh_revision as fresh
    with patch.multiple(fresh, ROOT=ROOT, RESERVE=RESERVE, ALLOCATION=DECK, SEED=31990500):
        fresh.allocate()


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    allocate()
