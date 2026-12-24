"""CL893. Repeat CL891 with a shift derived from movement in progress."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import lift_credit as study

ROOT = Path('artifacts/cl893_deadline_action')
ROLES = ('learned','fixed','clock')
SCRIPT = 'deadline_action'


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    with patch.multiple(study,ROOT=ROOT,ROLES=ROLES,SCRIPT=SCRIPT):
        return study.generate(g)


if __name__=='__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,study.source.room.ROOMS))+process_time()-start)
