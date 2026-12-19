"""CL624. Fresh active starts for testing learned response structure."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import fresh_revision as fresh
from .fresh_revision import base, game, replay, digest

ROOT = Path('artifacts/cl624_fresh_groups')
RESERVE = ROOT.parent/'tt2424_cl624_roster'
ALLOCATION = RESERVE/'allocation.json'


def main(arg):
    sys.setrecursionlimit(6000)
    write = base._write
    def save(path,d):
        f = Path(__file__)
        d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,d)
    with patch.multiple(fresh,ROOT=ROOT,ROLES=('online',),RESERVE=RESERVE,
                        ALLOCATION=ALLOCATION,SEED=31862400):
        if arg=='allocate':
            fresh.allocate()
        else:
            with patch.object(base,'_write',save),fresh.context():
                (game.run if arg=='live' else replay.run)(0)


if __name__=='__main__':
    main(sys.argv[1])
