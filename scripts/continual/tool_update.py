"""CL817. Condition the table-derived tool filters before a second offer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import second_drop as base

ROOT=Path('artifacts/cl817_tool_update')
ROLES=('update','shift')
SCRIPT='tool_update'
sim=base.sim


def attach(engine,parent):
    # CL814 reissues receipts on the original timeline. At each read add
    # only the marks already seen at that time, never the outcome or setup.
    remaining=iter([None]*len(parent['prefix']['prep'])+[
        dict(now=t['obs']['now'],frames=t['obs']['frames']) for t in parent['trace']])
    def step(header,msg):
        if 'receipt' in msg:
            msg=dict(msg,view=next(remaining))
        return engine(header,msg)
    return step


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g,roles=ROLES,script=SCRIPT,destination=path):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(script) as engine:
        for r,key,level,angle,j,camera,room in base.cases(g):
            with base.scenes.view(camera,room):
                for role in roles:
                    execute=attach(engine,r)
                    with base.continuation(r,level,role,execute) as recovery:
                        out=sim.motor.offer(key,role,model,lambda h,obs:execute(None,dict(obs=obs)))
                    rows.append(dict(out,previous=r['seed'],level=level,angle=angle,
                                     offer=j,recovery=recovery,origin=r['prefix']['origin']))
                print(g,j,key['seed'],flush=True)
    sim.play.save(destination(g),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        print('CPU',sum(pool.map(generate,[2,1,3,0])))
