"""CL802. A separate, simulated Ready adjustment before any offered ball."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch
from . import gravity_memory_score as prior

ROOT=Path('artifacts/cl802_learned_ready')
SCRIPT='learned_ready'
ROLES=('online','frozen','reset')
study,sim,old=prior.study,prior.sim,prior.old
panel=study.panel


def empty_view(key,angle,level):
    from .desk_marks import black_face
    rig,sensor=sim.motor.prior.rig_for(key['mode'],key['flex'])
    stream=sim.play.desk.optics.Stream(rig,sensor,False,key['seed']+200000)
    angles=[]
    with panel.mount(angle,level):
        w=sim.play.desk.World(rig,key['seed'],'drop')
        scene=replace(w.sample(-1.),fingers=None,ball=None)
        for i in range(5):
            im=stream.image(-1.9+i*.032,lambda t:scene)
            stream.index+=1
            _,shape=black_face(im)
            if shape is not None:
                a=old.ellipse(shape)
                if a is not None:
                    angles.append(a)
    return angles


def start(engine,key,estimate):
    header=dict(sign=key['sign'],swap=key['swap'],estimate=estimate)
    return engine(header,None)


@contextmanager
def prepared(angle,level,prefix):
    with panel.mount(angle,level):
        class Adjusted(sim.play.desk.World):
            def __init__(self,*args):
                super().__init__(*args)
                self.times[0]=-2.
                for i,row in enumerate(prefix['prep'],-45):
                    self.advance(i,row['steps'])
        with patch.object(sim.play.desk,'World',Adjusted):
            yield


def path(role,group):
    return ROOT/f'{role}-{group}.json.gz'


def update(mode,memory,trace):
    if mode=="reset":
        return memory
    if mode=='frozen' and memory[1]>1.e-8:
        return memory
    return prior.update(trace,memory)


def run(job):
    import cv2
    cv2.setNumThreads(1)
    mode,group=job
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    begin=process_time()
    rows=[]
    memory=[0.,0.]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(SCRIPT) as engine,study.optics(group):
        for key,level,angle,j in study.cases(group):
            angles=empty_view(key,angle,level)
            visual=median(angles) if angles else None
            estimate=old.Vertical(memory).read(visual)
            prefix=start(engine,key,estimate)
            with prepared(angle,level,prefix):
                r=sim.motor.offer(key,mode,model,lambda header,obs:engine(None,obs))
            after=update(mode,memory,r['trace'])
            rows.append(dict(r,angle=angle,level=level,offer=j,memory=memory,after=after,
                             angles=angles,estimate=estimate,prefix=prefix))
            print(mode,group,j,r['seed'],angle,estimate,len(r['contacts']),flush=True)
            memory=json.loads(json.dumps(after,allow_nan=False))
    sim.play.save(path(mode,group),rows)
    return process_time()-begin


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(role,g) for g in range(4) for role in ROLES])))
