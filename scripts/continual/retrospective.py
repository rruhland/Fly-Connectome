"""CL785. Direct retrospective updates with a held descent between opponents."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import feedback_control as old

ROOT=Path('artifacts/cl785_retrospective')
SCRIPT='retrospective'
ROLES=('plain','carry','shift')
sim=old.sim
exchange=old.exchange


def cases(group):
    for j in range(6):
        key,level=old.plan(group,j)
        key['seed']+=800
        yield key,level,j
        if j==1:
            yield dict(key,seed=78525+group),None,None


def law(level):
    if level is not None:
        return sim.change.law(level)
    class Held(sim.play.desk.World):
        def __init__(self,rig,seed,kind):
            super().__init__(rig,seed,'carry')
    return Held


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
            print(role,group,j,r['seed'],len(r['contacts']),memory['n'],flush=True)
    sim.play.save(path(role,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for g in range(4) for role in ROLES])))
