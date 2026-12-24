"""CL891. Matched opening and post-update motor comparisons."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import lift_probe as source, motion_prior as previous

ROOT = Path('artifacts/cl891_lift_credit')
ROLES = ('early','late')
SCRIPT = 'lift_credit'


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    cases = previous.batch(g)
    with (patch.multiple(source, ROOT=ROOT, SCRIPT=SCRIPT, ROLES=ROLES),
          patch.object(source.room, 'jobs', lambda _:cases)):
        return source.generate(g)


if __name__=='__main__':
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,source.room.ROOMS))+process_time()-start)
