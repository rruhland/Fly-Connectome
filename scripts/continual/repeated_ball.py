"""CL789. Constant per-object response on unannounced A to B to A histories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import feedback_control as old

ROOT=Path('artifacts/cl789_repeated_ball')
SCRIPT='repeated_ball'
ROLES=('plain','carry')
sim,exchange=old.sim,old.exchange


def cases(group):
    for j in range(9):
        block=j//3
        level=.84 if bool(group%2)^(block==1) else .70
        key=dict(seed=78901+group*9+j,flex=bool(group//2),mode='slow' if group in (1,2) else 'roll',
                 swap=bool(group%2),sign=(0,1,-1)[(j+block+group)%3])
        yield key,level,j


def law(level):
    class Persistent(sim.play.desk.World):
        def __init__(self,rig,seed,kind):
            super().__init__(rig,seed,kind)
            self.elasticity=level
    return Persistent


def path(role,group):
    return ROOT/f'{role}-{group}.json.gz'


def run(job,*,schedule=cases,destination=path):
    import cv2
    cv2.setNumThreads(1)
    role,group=job
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    memory=None
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for key,level,j in schedule(group):
            with patch.object(sim.play.desk,'World',law(level)):
                r=sim.motor.offer(key,role,model,exchange(engine,memory))
            memory=engine('save',None)
            rows.append(dict(r,memory=memory,level=level,offer=j))
            print(role,group,j,r['seed'],len(r['contacts']),memory,flush=True)
    sim.play.save(destination(role,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for role in ROLES for g in range(4)])))
