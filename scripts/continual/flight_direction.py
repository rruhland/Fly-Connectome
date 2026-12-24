"""CL797. Compare direction estimates on the unchanged CL794 releases."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import early_revision as base

ROOT=Path('artifacts/cl797_flight_direction')
SCRIPT='flight_direction'
ROLES=('plain','impulse','zero')
sim=base.sim


def path(role,group):
    return base.path('plain',group) if role=='plain' else ROOT/f'{role}-{group}.json.gz'


def run(job):
    import cv2
    cv2.setNumThreads(1)
    role,group=job
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    start=process_time()
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for key,level,j in base.cases(group):
            with patch.object(sim.play.desk,'World',base.law(level)):
                r=sim.motor.offer(key,role,model,engine)
            rows.append(dict(r,level=level,offer=j))
            print(role,group,j,r['seed'],len(r['contacts']),flush=True)
    sim.play.save(path(role,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(k,g) for g in range(4) for k in ROLES[1:]])))
