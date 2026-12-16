"""CL359. Independent native replay for all four control rules."""
import sys
from unittest.mock import patch
from . import center_panel_replay as witness,live_warning as job


def run(slot):
    with job.context(),patch.multiple(witness,ROOT=job.ROOT,ROLES=job.ROLES):
        witness.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
