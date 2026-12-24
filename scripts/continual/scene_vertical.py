"""CL805. A known patch of the world may return at a different image angle."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import learned_ready as ready

ROOT=Path('artifacts/cl805_scene_vertical')
sim,study,panel=ready.sim,ready.study,ready.panel
ROLLS=(-7.,2.,8.,-3.)
OPTICS=sim.play.desk.optics


@lru_cache(maxsize=12)
def texture(scene):
    # Stationary, unoriented painted shapes. No fiducial, horizon or camera data.
    import cv2
    a=np.full((900,1200,3),166,np.uint8)
    rng=np.random.default_rng(405301+scene)
    for _ in range(800):
        center=tuple(map(int,rng.integers([0,0],[1200,900])))
        size=tuple(map(int,rng.integers([3,4],[39,22])))
        color=int(rng.integers(105,236))
        cv2.ellipse(a,center,size,float(rng.uniform(0,180)),0.,360.,(color,)*3,-1,cv2.LINE_AA)
    return a


def wall(camera,scene):
    import cv2
    # Rectangular wall 60 cm beyond the neutral arm center.
    world=np.array([[-.60,y,z] for y,z in [(-1.2,.95),(1.2,.95),(1.2,-.85),(-1.2,-.85)]])
    pts=camera.project(world)
    src=np.array([[0,0],[1199,0],[1199,899],[0,899]],np.float32)
    mat=cv2.getPerspectiveTransform(src,pts.astype(np.float32))
    return cv2.warpPerspective(texture(scene),mat,(camera.width,camera.height),borderValue=(166,)*3)


@contextmanager
def view(camera,room,rolls=ROLLS):
    class FixedRoom(OPTICS.Stream):
        def __init__(self,rig,sensor,wrist,seed):
            super().__init__(rig,sensor,wrist,seed)
            if not wrist:
                self.background=wall(rig.table(),room)
    with patch.object(OPTICS,'Stream',FixedRoom),patch.object(study,'ROLLS',rolls),study.optics(camera):
        yield


def cases(g):
    # Rig parameters stay on the renderer side. Include an unchanged grip
    # with a camera change, a remount alone, and simultaneous changes.
    views=(0,0,1,1,2,2,3,3,0,1)
    angles=(0,1,1,2,0,2,1,1,0,0)
    for j,(v,a) in enumerate(zip(views,angles,strict=True)):
        key=next(panel.base.base.cases(g))[0]
        key=dict(key,seed=80501+10*g+j,sign=(0,1,-1)[(j+g)%3])
        scene=2*g+int(4<=j<7)
        camera=(g+v)%4
        tilt=(-2.5,2.5,0.)[(a+g)%3]
        yield key,(.70,.79,.83)[(j+2*g)%3],tilt,j,camera,scene
        if j==5:
            yield dict(key,seed=80541+g),None,tilt,None,camera,scene


def path(group):
    return ROOT/f'reset-{group}.json.gz'


def run(group):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    rows=[]
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(ready.SCRIPT) as engine:
        for key,level,angle,j,camera,room in cases(group):
            with view(camera,room):
                angles=ready.empty_view(key,angle,level)
                prefix=ready.start(engine,key,None)
                with ready.prepared(angle,level,prefix):
                    r=sim.motor.offer(key,'reset',model,lambda header,obs:engine(None,obs))
            rows.append(dict(r,angle=angle,level=level,offer=j,prefix=prefix,angles=angles,
                             memory=[0.,0.],after=[0.,0.],estimate=None))
            print(group,j,r['seed'],len(r['contacts']),len(angles),flush=True)
    sim.play.save(path(group),rows)
    return process_time()-start


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(run,range(4))))
