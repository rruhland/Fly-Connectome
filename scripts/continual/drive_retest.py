"""CL619. Preserve CL618 decisions under more frequent hidden changes."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import drive_motion as model, paired_rosters as roster
from .drive_motion import trial,ROLES
from .drive_filter import cuts,worker,digest

ROOT = Path('artifacts/cl619_drive_retest')


def stream(slot,n):
    a,b = (.69,1.31) if slot%2==0 else (1.31,.69)
    seq = (1.,a,b,a,1.,b)
    for i in range(n):
        block,pos = divmod(i,3)
        yield block,pos,1. if block==(n-1)//3 else seq[block%len(seq)]


@contextmanager
def context():
    def prepare(files):
        files.update((Path(__file__),Path(roster.__file__),model.ROOT/'results.json'))
        return model.prepare(files)
    with model.context(),patch.multiple(cuts,cases=roster.cases,ROOT=roster.ROOT),patch.multiple(
            trial,ROOT=ROOT,prepare=prepare,stream=stream):
        yield


if __name__=='__main__':
    with context():
        trial.run(int(sys.argv[1]))
