"""Reissue CL641 carry on the same build as CL1053 for exact prefix matching."""
from pathlib import Path
import sys
from unittest.mock import patch

from .response_transfer import ROOT,live,game,replay

CONTROL = ROOT/'carry/live-0.json.gz'


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(live,ROOT=ROOT,ROLES=('carry',)),live.context():
        (game.run if int(sys.argv[1])==0 else replay.run)(0)
