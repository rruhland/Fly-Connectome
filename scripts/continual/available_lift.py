"""CL1019. Vary the direct speed estimate on the CL960 low rebound panel."""
from pathlib import Path

from . import low_rebound as sim

ROOT = Path('artifacts/cl1019_available_lift')
SCRIPT = 'available_lift'
ROLES = ('broad','speed')


if __name__=='__main__':
    sim.run(ROOT,SCRIPT,ROLES)
