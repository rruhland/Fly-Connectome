"""CL1048. Sign-preserving credit on bounded commands."""
from pathlib import Path
import sys
from unittest.mock import patch

from .mode_play import play,base,Memory,ROLES,episode,swapped

ROOT = Path('artifacts/cl1048_positive_credit')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def study():
    return patch.multiple(play,ROOT=ROOT,SCRIPT='positive_credit',ROLES=ROLES,
                          Calibration=Memory,episode=episode,offers=base.offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
