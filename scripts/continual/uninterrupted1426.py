"""CL1426. Contemporaneous CL641 control, including native replay."""
from pathlib import Path
import sys
from unittest.mock import patch
from .pitch_interruption import live,ROOT,game,replay


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(live,ROOT=ROOT,ROLES=('carry',)),live.context():
        (game.run if int(sys.argv[1])==0 else replay.run)(0)
