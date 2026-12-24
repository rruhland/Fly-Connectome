"""CL820. Three incremental action distributions over the same preceding histories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import tool_update as prior

ROOT=Path('artifacts/cl820_motion_tail')
ROLES=('tail','fixed','command')
SCRIPT='motion_tail'


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    return prior.generate(g,ROLES,SCRIPT,path)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,[2,1,3,0])))
