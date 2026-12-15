"""CL249. Physically re-render optical views at matched CL247 decision states."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import tool_repeat as base
from .tool_repeat import camera,job,SHIFTS,digest,_read,_write

ROOT = Path('artifacts/cl249_camera_context')


def schedule(launch):
    ids = list(dict.fromkeys(launch))
    angles = np.random.default_rng(249).uniform(-1,1,(len(ids),4))*[5,5,10,.006]
    return angles[[ids.index(v) for v in launch]]


def run(slot):
    sys.setrecursionlimit(5000)
    from scipy.spatial.transform import Rotation
    import mujoco as mj
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    ref = camera.v.c.ROOT/'protocol.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',ref}
    files.update(Path(o.__file__) for o in (base,camera,camera.v,camera.v.c,job,job.access,job.access.stand,
                                            job.native,t,long,job.blade_rotation))
    d = job.native.checked(base.ROOT/f'trial-{slot}.npz',files)
    states = job.access.cases(files)
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,settings = job.setup(t,core,base.ANGLE*SHIFTS[slot]/job.STEP,files)
    a.streams = ('wrist',)
    a.model.camera('tt19_wrist').fovy[0] = 124.
    views = camera.v.c.WristViews(mj,a,dict(_read(ref)['camera'],vertical_fov_deg=124.),None)
    center = np.asarray(views.aperture)
    params = schedule(d['launch'])
    masks = []
    try:
        for i,(idx,pose) in enumerate(zip(d['index'],params,strict=True)):
            s = states.pop(tuple(idx))
            job.access.relocate(a,s,body,long,np.zeros(3))
            views.aperture = center
            reference = np.packbits(camera.red(camera.v.capture(mj,views,np.eye(3))),axis=-1)
            np.testing.assert_array_equal(reference,d['mask'][i])
            angle = Rotation.from_rotvec(np.deg2rad(pose[:3])).as_matrix()
            group = []
            for off in (0.,pose[3]):
                views.aperture = center-off*views.axes[:,2]
                rgb = camera.v.capture(mj,views,angle)
                group.append(np.packbits(camera.red(rgb),axis=-1))
            masks.append(group)
        assert not states
    finally:
        views.renderer.close()
        a.close()
        stock.close()
        t.L.P.S.M.WORLD[1].__exit__(None,None,None)
    dest = ROOT/f'views-{slot}.npz'
    np.savez_compressed(dest,mask=np.stack(masks),poses=params,index=d['index'])
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,settings=settings,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(masks),round(process_time()-start,2),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
