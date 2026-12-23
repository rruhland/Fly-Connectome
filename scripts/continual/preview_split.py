"""CL725. Leave the encounter and all confirmed learning signals unchanged."""
from pathlib import Path
import sys
from .rebound_preview import run, exchange, play

START, COUNT = 72501, 16
ROOT = Path('artifacts/cl725_preview_split')
ROLES = ('base','full','deadline','effort','both')


if __name__=='__main__':
    run(int(sys.argv[1]),start_seed=START,count=COUNT,roles=ROLES,root=ROOT,name='preview_split')
