"""CL677. Transfer only statistics from the selected table history."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import background_memory as right,earth_transfer as left
from .earth_transfer import warm,worker,digest,prior

ROOT = Path('artifacts/cl677_game_transfer')
PREFIX = dict(practice=0,first=1,full=8)
ROLES = tuple(PREFIX)
FIXTURES = dict(left=left,right=right)


def checkpoints(files):
    banks = {}
    for k,n in PREFIX.items():
        with patch.object(warm,'PREFIX',n):
            banks[k] = warm.warm(files)
    return banks


def run(i):
    files = {Path(__file__),Path(left.__file__),Path(right.__file__),Path(right.source.__file__)}
    banks = checkpoints(files)
    def build(_,view,role,make,*args):
        return prior.build(banks[role],view,'online',make,*args)
    launch = left.center.start.run
    def start(root,i,rigs,condition,roles,transform,deps):
        return launch(root,i,rigs,condition,roles,transform,(*deps,*files))
    for name,job in FIXTURES.items():
        target = ROOT/name
        target.mkdir(exist_ok=True)
        with patch.object(left.center.start,'run',start):
            if name=='left':
                with patch.multiple(left,ROOT=target,ROLES=ROLES,build=build):
                    left.run(i)
            else:
                with patch.object(right,'ROOT',target),patch.multiple(right.source,ROLES=ROLES,build=build):
                    right.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
