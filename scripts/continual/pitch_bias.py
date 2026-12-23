"""CL731. Pitch error inferred at past encounters."""
from pathlib import Path
import sys
from .rebound_preview import run,exchange,play

START, COUNT = 73101,12
ROOT = Path('artifacts/cl731_pitch_bias')
ROLES = ('base','lead','direction','online','fixed','reverse','cold')


if __name__=='__main__':
    run(int(sys.argv[1]),start_seed=START,count=COUNT,roles=ROLES,root=ROOT,name='pitch_bias')
