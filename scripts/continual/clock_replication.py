"""CL845. A chronological camera history followed by paired first drops."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import wrist_rebound as captures, ready_clock_control as control

panel=captures.panel
sim,prior=panel.sim,panel.fixed.prior
ROOT=Path('artifacts/cl845_clock_replication')
SOURCE=panel.study.image.ROOT/'results.json'
CAL=ROOT/'history.json.gz'
ROLES=('body','constant','local','carry','frozen')
AGES=(30,70,35,65)
SETTINGS=range(4)


def cases(g):
    for j in range(4):
        key=dict(seed=84501+4*g+j,sign=(0,1,-1)[(j+2*g+1)%3],flex=g in (1,2),
                 mode='roll' if g<2 else 'slow',swap=False)
        yield key,(.70,.79,.83)[(2*j+g+1)%3] if j<3 else None,(-2.5,2.5,0.)[(j+g)%3],j


@contextmanager
def view(g):
    with panel.scene.view(g,1700+g,(3.,-8.,7.,-4.)):
        original=sim.motor.prior.rig_for
        assert sim.motor.long_offer.study.old is sim.motor.prior
        def create(mode,flex):
            rig,sensor=original(mode,flex)
            return rig,replace(sensor,age=AGES[g]*.001,shutter=(.026,.032,.041,.044)[g],
                               gain=(.86,.91,.88,.90)[g])
        with patch.object(sim.motor.prior,'rig_for',create):
            yield


def collect():
    import cv2
    cv2.setNumThreads(1)
    model=json.loads(SOURCE.read_text())['model']
    body=panel.study.image.Body()
    records=[]
    try:
        with sim.play.engine(panel.fixed.SCRIPT) as engine:
            for g in SETTINGS:
                with view(g):
                    for key,level,angle,j in cases(g):
                        seed=key['seed']
                        rig,sensor=sim.motor.prior.rig_for(key['mode'],key['flex'])
                        obs=panel.study.image.trial(model,body,rig,sensor,angle,1700+g,seed+310000,212.,-.10)
                        estimate=obs['estimate']
                        prefix=panel.study.start(engine,key,estimate)
                        with panel.study.ready.prepared(angle,level,prefix):
                            world=captures.desk.World(rig,seed,'drop')
                            side=captures.capture(world,rig,sensor,False,seed+410000)
                            wrist=captures.capture(world,rig,sensor,True,seed+420000)
                        q=captures.motion.native.logs.counts(np.array([t['measured'][1:4] for t in prefix['prep']]))
                        records.append(dict(seed=seed,tilt=obs,origin=prefix['origin'],q=q.tolist(),
                                            side=side,wrist=wrist))
                print('captured',g,flush=True)
    finally:
        body.close()
    return records


def infer(history):
    bank=json.loads(captures.BANK.read_text())
    clock=control.clock.Clock(captures.motion.source_parameters()['lever'],bank)
    predictions=[]
    for rec in history:
        v=clock.observe(rec['side'],rec['wrist'],rec['q'])
        predictions.append(dict(v,body=1000/30,frozen=v['carry']))
    return predictions


def packets(g):
    data=sim.play.read(CAL)
    for key,level,angle,j in cases(g):
        i=4*g+j
        original=data['records'][i]
        assert original['seed']==key['seed']
        for role in ROLES:
            args=(key,level,angle,j,role,original['tilt']['estimate'])
            yield args,(original,data['predictions'][i][role])


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def replay(g):
    args,deliveries=zip(*packets(g))
    with patch.object(sim.motor.long_offer,'LAST',59),view(g),control.calibrated_engine(
            control.SCRIPT,iter(deliveries)) as engine:
        yield engine,args


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with replay(g) as (engine,jobs):
        for key,level,angle,j,role,estimate in jobs:
            prefix=panel.study.start(panel.policy(engine,role),key,estimate)
            with panel.study.ready.prepared(angle,level,prefix):
                r=sim.motor.offer(key,role,model,lambda header,obs:engine(None,obs))
            rows.append(dict(r,level=level,angle=angle,offer=j,prefix=prefix,estimate=estimate))
            if role=='frozen':
                print(g,j,key['seed'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


def generate_all():
    start=process_time()
    records=collect()
    sim.play.save(CAL,dict(records=records,predictions=infer(records)))
    cpu=process_time()-start
    with ProcessPoolExecutor(4) as pool:
        print('Generation CPU',sum(pool.map(generate,SETTINGS))+cpu)


if __name__=='__main__':
    generate_all()
