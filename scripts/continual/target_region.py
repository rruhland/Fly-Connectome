"""CL825. Test angle tolerance on the same public second-offer histories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import tool_update as prior

ROOT=Path('artifacts/cl825_target_region')
ROLES=('region',)
SCRIPT='target_region'


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    return prior.generate(g,ROLES,SCRIPT,path)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        print('CPU',sum(pool.map(generate,[2,1,3,0])))
