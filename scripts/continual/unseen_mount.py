"""CL798. An unseen change between gripper and racket, including the images."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from math import cos, sin, radians
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import early_revision as base

ROOT=Path('artifacts/cl798_unseen_mount')
ANGLES=(0,3,-3)
sim=base.sim


def rotation(degrees):
    c,s=cos(radians(degrees)),sin(radians(degrees))
    return np.array([[1.,0.,0.],[0.,c,s],[0.,-s,c]])


@contextmanager
def mount(degrees,level):
    # world.frames stores the original gripper pose. Only the face renderer
    # and ball dynamics see a tilted frame. Undo tilt for the attached lens.
    normal=base.law(level)
    if degrees==0:
        with patch.object(sim.play.desk,'World',normal):
            yield
        return
    R=rotation(degrees)
    original=sim.play.desk.optics.Rig.wrist

    def tool(frame):
        return replace(frame,rotation=frame.rotation @ R)

    def wrist(rig,frame):
        return original(rig,replace(frame,rotation=frame.rotation @ R.T))

    class Tilted(normal):
        def sample(self,t):
            return tool(super().sample(t))

        def move(self,dt,gravity,previous,current,t):
            return super().move(dt,gravity,tool(previous),tool(current),t)

    with patch.object(sim.play.desk.optics.Rig,'wrist',wrist),patch.object(sim.play.desk,'World',Tilted):
        yield


def cases(group):
    for j in range(4):
        key=next(base.base.cases(group))[0]
        idx=group*3+j
        held=j==3
        yield dict(key,seed=79813+group if held else 79801+idx,
                   sign=(0,1,-1)[(group+j)%3]),None if held else (.70,.82)[idx%2],j


def path(angle,group):
    return ROOT/f'mount{angle}-{group}.json.gz'


def run(job):
    import cv2
    cv2.setNumThreads(1)
    angle,group=job
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    start=process_time()
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(base.SCRIPT) as engine:
        for key,level,j in cases(group):
            with mount(angle,level):
                r=sim.motor.offer(key,'plain',model,base.exchange(engine,None))
            rows.append(dict(r,angle=angle,level=level,offer=j))
            print(angle,group,j,r['seed'],len(r['contacts']),flush=True)
    sim.play.save(path(angle,group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,[(k,g) for g in range(4) for k in ANGLES])))
