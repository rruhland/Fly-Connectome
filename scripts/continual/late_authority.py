"""CL787. Matched offers on the unchanged low-restitution panel."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import launch_energy as sim, lift_interval as panel

ROOT=Path('artifacts/cl787_late_authority')
SCRIPT='late_authority'
N,LAST=8,59
ROLES=('local','table','cut','coast')
conditions=sim.conditions


if __name__=='__main__':
    with patch.object(sim.play.desk,'World',sim.law('low')):
        panel.run(int(sys.argv[1]),sys.modules[__name__])
