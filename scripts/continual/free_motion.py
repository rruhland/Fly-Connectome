"""CL779. Reissue the low-law environment with a direct inverse."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import launch_energy as sim, lift_interval as panel

N,LAST=8,59
SCRIPT='free_motion'
ROOT=Path('artifacts/cl779_free_motion')
ROLES=('first','all')
conditions=sim.conditions


if __name__=='__main__':
    with patch.object(sim.play.desk,'World',sim.law('low')):
        panel.run(int(sys.argv[1]),sys.modules[__name__])
