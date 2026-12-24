"""CL771. Matched low-rebound histories and reloadable response populations."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import reference_motion as old

ROOT=Path('artifacts/cl771_population_control')
SCRIPT='population_control'
ROLES=('carry','table','cold','fixed','rotate','iso')
study=old.study


def path(role,flex):
    return ROOT/f'{role}-{int(flex)}.json.gz'


def exchange(engine,memory):
    def step(header,obs):
        return engine(dict(header,memory=memory) if header else None,obs)
    return step


def run(args):
    import cv2
    cv2.setNumThreads(1)
    role,flex=args
    start=process_time()
    model=study.play.desk.residual.fit(study.play.desk.residual.pairs()[:4],False)
    rows=[]
    memory=None
    with patch.object(study.motor.long_offer,'LAST',59), \
            patch.object(study.play.desk,'World',study.change.law(.70)),study.play.engine(SCRIPT) as engine:
        for n in range(old.N):
            key=old.conditions(n,flex)
            row=study.motor.offer(key,role,model,exchange(engine,memory))
            memory=engine('save',None)
            rows.append(dict(row,memory=memory))
            print(role,flex,n,len(row['contacts']),flush=True)
    study.play.save(path(role,flex),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(k,f) for k in ROLES for f in (False,True)])))
