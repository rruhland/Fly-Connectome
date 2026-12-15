"""CL068. Pair each wrist image with a longer grip at the same table onset."""
from contextlib import closing
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from .first_view import v,ANGLES,transfer,_read,_write,digest

ROOT = Path('artifacts/cl068_paired_grip')
PLAN = ROOT/'PROTOCOL.md'
ROT = np.array([[2,-6,3],[-4,1,6],[6,2,-4],[-1,5,2],[-5,-4,-3],[3,3,5]])


def table(slot):
    import mujoco as mj
    from scripts.experimental import tt2310_rapid_practice as t,tt2052_policy_transfer as s
    from scripts.experimental import tt19_so101 as body
    cap = v.cap
    with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+ANGLES[slot]):
        a,m,sim = t.L.setup(slot)
    cap.motor.check_model(a.model,ANGLES[slot])
    ref = cap.v.c.ROOT/'protocol.json'
    a.streams = ('wrist',)
    a.model.camera('tt19_wrist').fovy[0] = 124.
    views = cap.v.c.WristViews(mj,a,dict(_read(ref)['camera'],vertical_fov_deg=124.),None)
    blade = a.model.geom('learner_racket')
    np.testing.assert_allclose(blade.pos,[0.,0.,-.092])
    base = cap.ROOT/f'images-{slot}.npz'
    with np.load(base) as f:
        masks = f['masks']
    extended = []
    for i,(_,_,_,c,_) in enumerate(cap.motor.payload.groups(t,s,m)):
        if i<61:
            continue
        if i==148:
            break
        c.restore(a)
        mj.mj_forward(a.model,a.data)
        def observe():
            frame = cap.v.capture(mj,views,np.eye(3))
            return np.packbits(cap.red(frame),axis=-1)
        np.testing.assert_array_equal(observe(),masks[i,0])
        blade.pos[2] = -.104
        mj.mj_forward(a.model,a.data)
        extended.append(observe())
        blade.pos[2] = -.092
    a.close()
    t.L.P.S.M.WORLD[1].__exit__(None,None,None)
    assert len(extended)==87
    return dict(masks=np.stack(extended)),[base,ref,Path(cap.__file__),Path(cap.v.__file__),Path(body.__file__)]


def unseen():
    from scripts.experimental import tt19_so101 as body
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    rows = []
    for i,r in enumerate(ROT):
        group = []
        for angle in ANGLES:
            depth = (.096,.101)[i%2]
            with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+angle),patch.object(body,'_BLADE_DEPTH',depth):
                w = WristWorld(view='wrist')
            with closing(w):
                v.cap.motor.check_model(w.arena.model,angle)
                np.testing.assert_allclose(w.arena.model.geom('learner_racket').pos,[0.,0.,-depth])
                transfer.setup_camera(w,Rotation.from_rotvec(np.deg2rad(r)).as_matrix())
                w.reset(31568000+i)
                group.append(w.rgb()['wrist'])
                assert w.ticks==0
        rows.append(group)
    return dict(rgb=np.stack(rows)),[Path(body.__file__),Path(transfer.__file__)]


def run(slot):
    start = process_time()
    sys.setrecursionlimit(5000)
    d,files = table(slot) if slot<3 else unseen()
    data = ROOT/f'views-{slot}.npz'
    np.savez_compressed(data,**d)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in [PLAN,data,Path(__file__),*files]}))
    print(slot,process_time()-start,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
