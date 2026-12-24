"""CL854. Independent closed-loop histories with a hidden change and restoration."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import response_controls as base, exposure_cache

study,sim,panel=base.study,base.sim,base.panel
ROOT=Path('artifacts/cl854_response_recall')
SCRIPT='response_recall'
TEMPLATE=base.ROOT/'donor.json'
ROLES=('play','reset','pool','recall','wrong','fixed')
STREAMS=range(2)
AGES=(32,66,47,58,36,69)


def alternate(g):
    return bool((g//3)^(g%3==1))


def cases(g):
    for j in range(3):
        key=dict(seed=85401+g*3+j,sign=(0,1,-1)[(j+g)%3],flex=g in (1,2,3),
                 mode='slow' if g in (1,3,5) else 'roll',swap=False)
        yield key,(.70,.79,.83)[(2*j+g+1)%3] if j<2 else None,(-2.5,0.,2.5)[(j+2*g)%3],j


@contextmanager
def view(g):
    with panel.scene.view((g+1)%4,1800+g,((8.,-6.,1.,-3.,7.,-9.)[g],)*4):
        original=sim.motor.prior.rig_for
        def optics(mode,flex):
            rig,sensor=original(mode,flex)
            return rig,replace(sensor,age=.001*AGES[g],shutter=(.030,.043,.028,.045,.033,.038)[g],
                               gain=(.89,.87,.92,.88,.91,.87)[g])
        with patch.object(sim.motor.prior,'rig_for',optics):
            yield


def bind(engine,g,role,history):
    def tick(header,sample):
        if header is not None:
            header=dict(header,mechanics=alternate(g),variant=role,
                        history=history if role in ('recall','wrong','pool') else [],
                        template=json.loads(TEMPLATE.read_text())['taps'] if role=='fixed' else None)
        return engine(header,sample)
    return tick


def validate_packets(row):
    raw=row['prefix']['prep']+row['trace']
    q=np.array([t['encoder'] for t in raw])
    measured=np.array([t['measured'][1:4] for t in raw])
    np.testing.assert_array_equal(q,np.floor(measured/base.STEP+.5)*base.STEP)
    # Only the quantized encoder and reference are retained across attempts.
    observed=[dict(issued=t['issued'],measured=[0,*t['encoder'],0]) for t in raw]
    return {k:v for k,v in base.fit([observed]).items() if k in ('gram','rhs')}


def collect():
    import cv2
    cv2.setNumThreads(1)
    records=[]
    body=panel.study.image.Body()
    model=json.loads(study.SOURCE.read_text())['model']
    try:
        with sim.play.engine(SCRIPT) as engine:
            for g in range(6):
                with view(g):
                    for key,level,angle,j in cases(g):
                        seed=key['seed']
                        rig,sensor=sim.motor.prior.rig_for(key['mode'],key['flex'])
                        tilt=panel.study.image.trial(model,body,rig,sensor,angle,1800+g,seed+310000,212.,-.10)
                        prefix=panel.study.start(bind(engine,g,'reset',[]),key,tilt['estimate'])
                        with panel.study.ready.prepared(angle,level,prefix):
                            world=study.captures.desk.World(rig,seed,'drop')
                            side=study.captures.capture(world,rig,sensor,False,seed+410000)
                            wrist=study.captures.capture(world,rig,sensor,True,seed+420000)
                        counts=np.array([t['encoder'] for t in prefix['prep']])/base.STEP
                        records.append(dict(seed=seed,tilt=tilt,origin=prefix['origin'],q=counts.astype(int).tolist(),
                                            side=side,wrist=wrist))
                print('captured',g,flush=True)
    finally:
        body.close()
    predicted=sum([study.infer(records[9*i:9*i+9]) for i in STREAMS],[])
    return dict(records=records,predictions=predicted,
                hashes={str(p):sha256(p.read_bytes()).hexdigest() for p in (TEMPLATE,study.SOURCE,study.captures.BANK)})


def tasks(stream):
    src=sim.play.read(ROOT/'calibration.json.gz')
    for g in range(3*stream,3*stream+3):
        for key,level,angle,j in cases(g):
            i=3*g+j
            r=src['records'][i]
            assert key['seed']==r['seed']
            yield g,(key,level,angle,j,r['tilt']['estimate']),(r,src['predictions'][i]['carry'])


def arguments(case,role):
    return (*case[:4],role,case[-1])


def path(stream,slot):
    return ROOT/f'part-{stream}-{slot}.json.gz'


def roles(slot):
    return ROLES[slot::2]


def generate(job):
    import cv2
    cv2.setNumThreads(1)
    stream,slot=job
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    batch=list(tasks(stream))
    policies=roles(slot)
    notes={k:[] for k in policies}
    saved=[]
    with study.control.calibrated_engine(SCRIPT,(p for g,case,p in batch for k in policies)) as engine:
        for g,case,_ in batch:
            with view(g),exposure_cache.shared() as stats:
                for k in policies:
                    r=base.issue(arguments(case,k),bind(engine,g,k,notes[k]),engine,model,59)
                    notes[k].append(validate_packets(r))
                    saved.append(r)
            print(g,case[0]['seed'],slot,stats.hits,stats.rendered,flush=True)
    sim.play.save(path(stream,slot),saved)
    return process_time()-start


if __name__=='__main__':
    import sys
    start=process_time()
    if sys.argv[1:]==['calibrate']:
        sim.play.save(ROOT/'calibration.json.gz',collect())
        print('Calibration CPU',process_time()-start)
    elif sys.argv[1:]==['issue']:
        with ProcessPoolExecutor(4) as pool:
            print('CPU',sum(pool.map(generate,[(i,j) for i in STREAMS for j in range(2)]))+process_time()-start)
    else:
        raise SystemExit('Use calibrate or issue')
