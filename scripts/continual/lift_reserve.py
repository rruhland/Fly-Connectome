"""CL1020. Compare online and prior energy replacement on the CL960 low rebound panel."""
from pathlib import Path

from . import low_rebound as sim

ROOT = Path('artifacts/cl1020_lift_reserve')
SCRIPT = 'lift_reserve'
ROLES = ('broad','prior')


if __name__=='__main__':
    sim.run(ROOT,SCRIPT,ROLES)
