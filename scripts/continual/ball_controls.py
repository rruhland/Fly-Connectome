"""CL790. Archived plain and updating policies, plus four prospective controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import repeated_ball as previous

ROOT=Path('artifacts/cl790_ball_controls')
SCRIPT='ball_controls'
ROLES=('snapshot','reverse','time','demand')
sim=previous.sim


def path(role,group):
    return ROOT/f'{role}-{group}.json.gz'


def run(job):
    import cv2
    cv2.setNumThreads(1)
    role,g=job
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    memory=None
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for key,level,j in previous.cases(g):
            with patch.object(sim.play.desk,'World',previous.law(level)):
                r=sim.motor.offer(key,role,model,previous.exchange(engine,memory))
            memory=engine('save',None)
            rows.append(dict(r,memory=memory,level=level,offer=j))
            print(role,g,j,r['seed'],len(r['contacts']),memory,flush=True)
    sim.play.save(path(role,g),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for role in ROLES for g in range(4)])))
