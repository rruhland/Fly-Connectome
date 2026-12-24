"""CL791. Both change orders for each body and camera combination."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import repeated_ball as previous

ROOT=Path('artifacts/cl791_ball_replication')


def cases(group):
    rig=group%4
    for key,level,j in previous.cases(rig):
        if group>=4:
            level=.70 if level==.84 else .84
        sign=(-1,1,0)[(group+2*j+j//3)%3]
        yield dict(key,seed=79101+group*9+j,sign=sign),level,j


def path(role,group):
    return ROOT/f'{role}-{group}.json.gz'


def run(job):
    return previous.run(job,schedule=cases,destination=path)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for g in range(8) for role in previous.ROLES])))
