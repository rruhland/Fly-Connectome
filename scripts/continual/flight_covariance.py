"""CL1034. Current flight vs a fixed frequency under the same moment controller."""
from pathlib import Path

from . import low_rebound as sim

ROOT = Path('artifacts/cl1034_flight_covariance')
SCRIPT = 'flight_covariance'
ROLES = ('broad','target')


if __name__=='__main__':
    sim.run(ROOT,SCRIPT,ROLES)
