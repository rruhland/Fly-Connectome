"""CL173. Render camera substitutions without changing the table trajectory."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from . import single_drop as drop,self_view as view
from .single_drop import _read,_write,digest,live,TOOLS

ROOT = Path('artifacts/cl173_camera_recall')
POSES = [(0,0,0,0),(0,0,8,0),(0,0,-8,0),(3,-4,8,.006),(-3,4,-8,-.006)]


def render(slot):
    sys.setrecursionlimit(5000)
    import mujoco as mj
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    start = process_time()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    src = drop.ROOT/f'case-{slot}/zero/direct'
    files = {Path(__file__),ROOT/'PROTOCOL.md',drop.ROOT/'results.json',live.CAMERA,w.G.S.C.NEAR.source.PLAN}
    files.update(Path(o.__file__) for o in (view,view.c,w,far,live,live.base.stand,drop.old))
    images = []
    with (patch.object(drop.old,'ANGLES',TOOLS),drop.old.scene(slot),live.base.stand.arena_context(),
          w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),patch.object(w.N,'S',far),
          w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        live.base.old.base.check(a.model,TOOLS[slot]/.06)
        cam = a.model.camera('tt19_wrist')
        cfg = dict(_read(live.CAMERA)['camera'],vertical_fov_deg=124.)
        for i in range(4):
            path = src/f'fixed-{i:02}.json.gz'
            photo = src/f'grip-{i:02}.npz'
            files.update([path,photo])
            g = _read(path)
            assert g['impulse']['grip']==digest(photo)
            p = g['points'][0]
            a.launch(p['shot'],card=p['card'])
            old = float(cam.fovy[0])
            try:
                cam.fovy[0] = 124.
                views = view.c.WristViews(mj,a,cfg,None)
                base = np.array(views.aperture)
                group = []
                for x,y,z,off in POSES:
                    views.aperture = base-off*views.axes[:,2]
                    group.append(view.capture(mj,views,Rotation.from_rotvec(np.deg2rad([x,y,z])).as_matrix()))
                with np.load(photo) as f:
                    np.testing.assert_array_equal(group[0],f['rgb'])
                images.append(group)
            finally:
                cam.fovy[0] = old
    path = ROOT/f'views-{slot}.npz'
    np.savez_compressed(path,rgb=np.array(images))
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    render(int(sys.argv[1]))
