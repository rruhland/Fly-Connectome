"""CL799. Supply a correct orientation to a simulated pitch request."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import unseen_mount as experiment

ROOT=Path('artifacts/cl799_mount_credit')
ROLES=('plain','early','later')
SCRIPT='mount_credit'
sim=experiment.sim


def path(role,angle,group):
    if role=='plain':
        return experiment.path(angle,group)
    return ROOT/f'{role}{angle}-{group}.json.gz'


def assist(engine,angle):
    def call(header,obs):
        return engine(dict(header,offset=angle) if header else None,obs)
    return call


def run(job):
    import cv2
    cv2.setNumThreads(1)
    role,angle,group=job
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    start=process_time()
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine:
        for key,level,j in experiment.cases(group):
            with experiment.mount(angle,level):
                r=sim.motor.offer(key,role,model,assist(engine,angle))
            rows.append(dict(r,angle=angle,level=level,offer=j))
            print(role,angle,group,j,r['seed'],len(r['contacts']),flush=True)
    sim.play.save(path(role,angle,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(k,a,g) for g in range(4) for a in (-3,3) for k in ROLES[1:]])))
