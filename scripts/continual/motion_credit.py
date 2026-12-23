"""CL726. Learn the effect of issued increments during ordinary motion."""
from pathlib import Path
import sys
from .rebound_preview import run, exchange, play

START, COUNT = 72601, 16
ROOT = Path('artifacts/cl726_motion_credit')
ROLES = ('base','full','lead','online','frozen','crossed','omit')


if __name__=='__main__':
    run(int(sys.argv[1]),start_seed=START,count=COUNT,roles=ROLES,root=ROOT,name='motion_credit')
