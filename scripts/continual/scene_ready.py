"""CL807. Each readout sees its own serialized, causally acquired memory."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import scene_vertical_score as learner

ROOT=Path('artifacts/cl807_scene_ready')
ROLES=('bank','latest','first','pooled')
ready,sim,study=learner.ready,learner.sim,learner.study


def path(role,group):
    return ROOT/f'{role}-{group}.json.gz'


def run(job):
    import cv2
    cv2.setNumThreads(1)
    role,group=job
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    memory=[]
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(ready.SCRIPT) as engine:
        for key,level,angle,j,camera,room in study.cases(group):
            with study.view(camera,room):
                angles,current=learner.observe(key,angle,level)
                predictions,best=learner.recall(memory,current,angles)
                estimate=predictions[role]
                prefix=ready.start(engine,key,estimate)
                with ready.prepared(angle,level,prefix):
                    r=sim.motor.offer(key,role,model,lambda header,obs:engine(None,obs))
            after=learner.learn(memory,current,r['trace'])
            rows.append(dict(r,angle=angle,level=level,offer=j,prefix=prefix,angles=angles,
                             before_hash=learner.digest(memory),after_hash=learner.digest(after),
                             estimate=estimate,best=best))
            print(group,role,j,r['seed'],estimate,len(r['contacts']),flush=True)
            memory=json.loads(json.dumps(after,allow_nan=False))
    sim.play.save(path(role,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for role in ROLES for g in range(4)])))
