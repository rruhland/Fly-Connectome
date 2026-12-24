"""CL834. Crossed actuator stress, ball and nominal grip tests."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import fixed_direction as fixed

study,sim=fixed.study,fixed.study.sim
scene=study.baseline.scene
ROOT=Path('artifacts/cl834_crossed_desk')
ROLES=('learn','body','frozen')
ROLLS=(-5.,6.,-1.,4.,-9.,9.)


def view(g):
    # Preserve matched walls for calibration and play. Use CL805 optics.
    return scene.view(g%4,1500+g,(ROLLS[g],)*4)


def offers(g):
    for j in range(4):
        row,block=g%3,g//3
        col=(j+2*row+block)%3
        level=(.70,.79,.83)[col] if j<3 else None
        angle=(-2.5,0.,2.5)[(row+col+block)%3]
        k=dict(seed=83401+g*3+j if j<3 else 83419+g,sign=(0,1,-1)[(row-col+block)%3],
               flex=bool(block),mode='slow' if g%2 else 'roll',swap=False)
        yield k,level,angle,j


def collect():
    import cv2
    cv2.setNumThreads(1)
    source=study.image.ROOT/'results.json'
    model=json.loads(source.read_text())['model']
    body=study.image.Body()
    records=[]
    try:
        for g in range(6):
            with view(g):
                for key,level,angle,j in offers(g):
                    rig,sensor=sim.motor.prior.rig_for(key['mode'],key['flex'])
                    r=study.image.trial(model,body,rig,sensor,angle,1500+g,834201+4*g+j,212.,-.10)
                    records.append(dict(r,drop=key['seed']))
    finally:
        body.close()
    return dict(rows=records,sha256=sha256(source.read_bytes()).hexdigest())


def cases(g):
    data=json.loads((ROOT/'observations.json').read_text())
    for key,level,angle,j in offers(g):
        r=data['rows'][g*4+j]
        assert r['drop']==key['seed'] and angle==r['target']
        for role in ROLES:
            yield key,level,angle,j,role,0. if role=='learn' else r['estimate']


def path(g):
    return ROOT/f'part-{g}.json.gz'


def policy(engine,role):
    def tick(header,sample):
        if header is not None:
            header=dict(header,frozen=role=='frozen')
        return engine(header,sample)
    return tick


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(fixed.SCRIPT) as engine,view(g):
        for key,level,angle,j,role,estimate in cases(g):
            prefix=study.start(policy(engine,role),key,estimate)
            with study.ready.prepared(angle,level,prefix):
                r=sim.motor.offer(key,role,model,lambda header,obs:engine(None,obs))
            rows.append(dict(r,level=level,angle=angle,offer=j,prefix=prefix,estimate=estimate))
            print(g,j,role,key['seed'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    start=process_time()
    (ROOT/'observations.json').write_text(json.dumps(collect(),indent=2,allow_nan=False)+'\n')
    cpu=process_time()-start
    with ProcessPoolExecutor(3) as pool:
        print('CPU',sum(pool.map(generate,range(6)))+cpu)
