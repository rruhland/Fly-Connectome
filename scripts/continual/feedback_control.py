"""CL777. Direct joint feedback with sensorimotor memory on changing histories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import population_control as old

ROOT=Path('artifacts/cl777_feedback_memory')
ROLES=('carry','plain','reset','snapshot','mismatch','signed')
SCRIPT='feedback_control'
sim=old.study
exchange=old.exchange


def plan(group,j):
    different=2<=j<4
    level=.84 if (group+j)%2 else .70
    return dict(seed=77701+6*group+j,flex=bool(group//2)^different,
                swap=bool(group%2)^different,mode='slow' if (group//2+j)%2 else 'roll',
                sign=(0,-1,1)[(group+j)%3]),level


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
        for j in range(6):
            key,level=plan(group,j)
            with patch.object(sim.play.desk,'World',sim.change.law(level)):
                r=sim.motor.offer(key,role,model,exchange(engine,memory))
            memory=engine('save',None)
            notes=[x['feedback'] for x in r['trace']]
            rows.append(dict(r,memory=memory,level=level))
            print(role,group,j,len(r['contacts']),sum(x['event'] is not None for x in notes),
                  sum(x['examples'] for x in notes),sum(x['labels'] for x in notes),flush=True)
    sim.play.save(path(role,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for role in ROLES for g in range(4)])))
