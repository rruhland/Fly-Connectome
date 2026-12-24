"""CL794. Revisit an opening estimate with a current optical velocity."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import repeated_ball as base, retrospective as old

ROOT=Path('artifacts/cl794_early_revision')
SCRIPT='early_revision'
ROLES=('plain','fresh','carry')
sim,exchange=base.sim,base.exchange


def cases(group):
    blocks=((0,0,1,2,2,0),(2,1,1,0,2,2),(2,2,0,1,1,2),(0,1,1,2,0,0))
    for key,_,j in base.cases(group):
        if j>=6:
            break
        key=dict(key,seed=79401+6*group+j,sign=(-1,0,1)[(j+group)%3])
        yield key,(.68,.77,.86)[blocks[group][j]],j
        if j==2:
            yield dict(key,seed=79425+group),None,None


def law(level):
    return old.law(None) if level is None else base.law(level)


def path(role,group):
    return ROOT/f'{role}-{group}.json.gz'


def run(job):
    import cv2
    cv2.setNumThreads(1)
    role,group=job
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    memory=None
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for key,level,j in cases(group):
            with patch.object(sim.play.desk,'World',law(level)):
                r=sim.motor.offer(key,role,model,exchange(engine,memory))
            memory=engine('save',None)
            rows.append(dict(r,memory=memory,level=level,offer=j))
            print(role,group,j,r['seed'],len(r['contacts']),memory,flush=True)
    sim.play.save(path(role,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for g in range(4) for role in ROLES])))
