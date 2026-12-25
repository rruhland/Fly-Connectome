"""CL1102. Reserve fresh launches after training the new movement."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path('artifacts/cl1102_inward_play')
RESERVE = ROOT.parent/'tt2430_cl1102_roster'
DECK = RESERVE/'allocation.json'


def allocate():
    from . import fresh_revision as fresh
    with patch.multiple(fresh, ROOT=ROOT, RESERVE=RESERVE, ALLOCATION=DECK, SEED=32010200):
        fresh.allocate()


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    allocate()
