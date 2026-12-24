"""CL830. An empty-view estimate followed by an independently requested Ready."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import drive_gain as baseline, gripper_reference as image, learned_ready as ready

ROOT=Path('artifacts/cl830_body_level')
SCRIPT='body_level'
ROLES=('body','exact')
sim=baseline.sim


def collect():
    import cv2
    cv2.setNumThreads(1)
    source=image.ROOT/'results.json'
    fit=json.loads(source.read_text())
    body=image.Body()
    records=[]
    try:
        for g in range(4):
            with baseline.scene.view(g,300+g):
                for key,level,angle,j in baseline.cases(g):
                    seed=829201+3*g+j if level is not None else 829213+g
                    rig,sensor=sim.motor.prior.rig_for(key['mode'],key['flex'])
                    r=image.trial(fit['model'],body,rig,sensor,angle,300+g,seed,212.,-.10)
                    if level is not None:
                        assert r['estimate']==fit['rows']['nominal'][g*3+j]['estimate']
                    records.append(dict(r,drop=key['seed']))
    finally:
        body.close()
    return dict(rows=records,sha256=sha256(source.read_bytes()).hexdigest())


def path(g):
    return ROOT/f'part-{g}.json.gz'


def start(engine,key,estimate):
    return engine(dict(estimate=estimate,sign=key['sign'],swap=key['swap']),None)


def cases(g):
    data=json.loads((ROOT/'observations.json').read_text())
    for key,level,angle,j in baseline.cases(g):
        r=data['rows'][g*4+j]
        assert r['drop']==key['seed'] and angle==r['target']
        for role in ROLES:
            yield key,level,angle,j,role,r['estimate'] if role=='body' else angle


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start_time=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine,baseline.scene.view(g,20+g):
        for key,level,angle,j,role,estimate in cases(g):
            prefix=start(engine,key,estimate)
            with ready.prepared(angle,level,prefix):
                r=sim.motor.offer(key,role,model,lambda header,obs:engine(None,obs))
            rows.append(dict(r,level=level,angle=angle,offer=j,prefix=prefix,estimate=estimate))
            print(g,j,role,key['seed'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start_time


if __name__=='__main__':
    start_time=process_time()
    (ROOT/'observations.json').write_text(json.dumps(collect(),allow_nan=False,indent=2)+'\n')
    cpu=process_time()-start_time
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate,range(4)))+cpu)
