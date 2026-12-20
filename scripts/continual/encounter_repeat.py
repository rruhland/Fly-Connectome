"""CL694. Separate table history, new releases, unchanged online interventions."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import second_encounter as trial

ROOT = Path('artifacts/cl694_encounter_repeat')
ROLES = ('reset','frozen','cold','carry','swap')


def condition(i):
    tag,angle,(_,params) = trial.ORIGINAL(i)
    j,k = divmod(i,2)
    sign = 1-2*k
    start = ((sign*.003,(.005,-.002)[j],(.253,.272,.281,.268)[i]),
             (-sign*(.042,.052)[j],(.014,-.022)[k],(.014,-.013)[j]))
    return tag,angle,(start,params)


def context():
    acquire = trial.warm
    def warm(files):
        files.update((Path(__file__),trial.ARCHIVE/'results.json'))
        return acquire(files)
    return patch.multiple(trial,ROOT=ROOT,ROLES=ROLES,SOURCE='second_pooled',condition=condition,warm=warm)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with context():
        trial.run(int(sys.argv[1]))
