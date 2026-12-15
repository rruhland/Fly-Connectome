"""CL099. Perturb the optical center of the gripper camera at launch only."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np
from . import switched_capture as cap,grip_switch_score as prior,self_view as view
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl099_view_offset')
PLAN = ROOT/'PROTOCOL.md'
STEPS = (0.,.006,-.006)


def render(slot):
    sys.setrecursionlimit(5000)
    start = process_time()
    import mujoco as mj
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    files = {PLAN,Path(__file__),prior.ROOT/'results.json',cap.fixed.CAMERA,w.G.S.C.NEAR.source.PLAN}
    files.update(Path(o.__file__) for o in (w,far,cap,prior,cap.fixed,cap.varied,view,view.c,cap.fixed.base.stand))
    folder = prior.job.folder(slot,'zero')
    groups = []
    with (cap.scene(1,slot),cap.fixed.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,_),patch.object(w.N,'S',far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        cap.fixed.base.old.base.check(a.model,prior.job.ANGLES[slot]/.06)
        cam = a.model.camera('tt19_wrist')
        cfg = dict(_read(cap.fixed.CAMERA)['camera'],vertical_fov_deg=124.)
        for i in range(4):
            src = folder/f'fixed-{i:02}.json.gz'
            files.update([src,folder/f'grip-{i:02}.npz'])
            g = _read(src)
            p = g['points'][0]
            a.launch(p['shot'],card=p['card'])
            old = float(cam.fovy[0])
            try:
                cam.fovy[0] = 124.
                views = view.c.WristViews(mj,a,cfg,None)
                base = np.array(views.aperture)
                images = []
                for d in STEPS:
                    views.aperture = base-d*views.axes[:,2]
                    rgb = view.capture(mj,views,view.rotation(i))
                    if not d:
                        np.testing.assert_array_equal(rgb,prior.frame(folder,i,g))
                    images.append(rgb)
                groups.append(images)
            finally:
                cam.fovy[0] = old
    dest = ROOT/f'views-{slot}.npz'
    np.savez_compressed(dest,rgb=np.array(groups))
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    render(int(sys.argv[1]))
