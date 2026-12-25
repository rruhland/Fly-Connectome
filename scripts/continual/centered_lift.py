"""CL1041. Condition the center of unforced paddle motion only."""
from pathlib import Path
import sys
from unittest.mock import patch

from .mode_play import play,base,Memory,ROLES,episode,swapped

ROOT = Path('artifacts/cl1041_motion_carry')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def study():
    return patch.multiple(play,ROOT=ROOT,SCRIPT='centered_lift',ROLES=ROLES,
                          Calibration=Memory,episode=episode,offers=base.offers)


if __name__=='__main__':
    with study():
        play.generate(int(sys.argv[1]))
