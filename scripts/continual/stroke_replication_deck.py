"""CL914. Reserve fresh launches after training the new movement."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path('artifacts/cl914_stroke_replication')
RESERVE = ROOT.parent/'tt2428_cl914_roster'
DECK = RESERVE/'allocation.json'


def allocate():
    from . import fresh_revision as fresh
    with patch.multiple(fresh, ROOT=ROOT, RESERVE=RESERVE, ALLOCATION=DECK, SEED=31991400):
        fresh.allocate()


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    allocate()
