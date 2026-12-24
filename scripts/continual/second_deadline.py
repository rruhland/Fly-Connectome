"""CL961. A shared increment for successive estimated arrivals."""
from pathlib import Path

from . import low_rebound as sim

ROOT = Path('artifacts/cl961_second_deadline')
SCRIPT = 'second_deadline'
ROLES = ('broad', 'period', 'rest')


if __name__ == '__main__':
    sim.run(ROOT, SCRIPT, ROLES)
