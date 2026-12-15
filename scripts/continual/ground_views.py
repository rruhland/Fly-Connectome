"""CL281. Compact gripper camera under independent changes to tool and camera."""
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import jaw_context_score as visual,signal_trials as states,tool_contrast_score as examples
from .jaw_context import camera,jaw,digest,_read,_write

ROOT = Path('artifacts/cl281_wrist_grounding')
job = examples.job


def practice(files,slot):
    trials,_,_ = examples.load(files)
    info = trials[slot]
    _,_,_,cuts = job.prior.job.prior.load(files)
    saved = job.native.trial.cuts(cuts,files)
    for idx,launch in zip(info['index'],info['launch'],strict=True):
        yield -1,int(launch),saved[idx]


def test(files):
    for group,s,r,_,_ in states.inputs(files):
        yield group,r['launch'],s


def schedule(ids,training):
    unique = list(dict.fromkeys(ids))
    poses = np.random.default_rng(281+int(training)).uniform(-1.,1.,(len(unique),4))*[5.,5.,10.,.006]
    return poses[[unique.index(v) for v in ids]]


def run(stage,slot):
    sys.setrecursionlimit(5000)
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    ref = camera.v.c.ROOT/'protocol.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',ref}
    files.update(Path(v.__file__) for v in (camera,camera.v,camera.v.c,jaw.previous,job,job.access,
           job.access.stand,job.blade_rotation,t,long,states,states.repeat,states.job,states.prior,states.prior.session,
           examples,job.prior.job.prior,job.native.trial))
    assert stage in ('practice','test')
    training = stage=='practice'
    angle = job.SHIFTS[slot]*(job.STEP if training else states.job.ANGLE)
    rows = list(practice(files,slot) if training else test(files))
    assert len(rows)==(52 if training else 40)
    panels,ids,starts = zip(*rows,strict=True)
    poses = schedule(ids,training)
    a,body,sim,stock,guard,settings = job.setup(t,core,angle/job.STEP,files)
    a.streams = ('wrist',)
    a.model.camera('tt19_wrist').fovy[0] = 124.
    views = camera.v.c.WristViews(mj,a,dict(_read(ref)['camera'],vertical_fov_deg=124.),None)
    center = np.array(views.aperture)
    masks,samples = [],[]
    try:
        for s,p in zip(starts,poses,strict=True):
            job.access.relocate(a,s,body,long,np.zeros(3))
            assert not guard.violations(a.data,update=False)
            np.testing.assert_allclose(a.joints,s['q'],atol=1.e-9,rtol=0.)
            angle = Rotation.from_rotvec(np.deg2rad(p[:3])).as_matrix()
            views.aperture = center-p[3]*views.axes[:,2]
            rgb = camera.v.capture(mj,views,angle)
            assert rgb.shape==(288,384,3)
            masks.append(np.packbits([camera.red(rgb),jaw.previous.mask(rgb)],axis=-1))
            if len(samples)<2:
                samples.append(rgb.copy())
    finally:
        views.renderer.close()
        a.close()
        stock.close()
        t.L.P.S.M.WORLD[1].__exit__(None,None,None)
    dest = ROOT/f'{stage}-{slot}.npz'
    np.savez_compressed(dest,masks=masks,samples=samples,launch=ids,panel=panels,poses=poses)
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,settings=settings,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(stage,slot,len(rows),round(process_time()-start,1),flush=True)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
