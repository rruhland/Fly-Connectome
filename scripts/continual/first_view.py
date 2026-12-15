"""CL067. Test which table cues survive an extension of the racket grip."""
from contextlib import closing, contextmanager
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import visual_recall as v, visual_transfer as transfer
from .live_score import digest, _write, _read

ROOT = Path('artifacts/cl067_first_view')
DATA = ROOT/'frames.npz'
PLAN = ROOT/'PROTOCOL.md'
ANGLES = v.cap.motor.ANGLES
NAMES = ('area','raw','aspect')


@contextmanager
def assembly(slot):
    from scripts.experimental import tt19_so101 as body
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    with longer_neck(), patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+ANGLES[slot]):
        yield


def check(model,slot):
    from scipy.spatial.transform import Rotation
    blade = model.geom('learner_racket')
    np.testing.assert_allclose(blade.pos,[0.,0.,-.098])
    n = Rotation.from_quat(np.roll(blade.quat,-1)).as_matrix()[:,2]
    np.testing.assert_allclose(Rotation.from_rotvec([0.,0.,-ANGLES[slot]]).apply(n),
                               np.sqrt(.5)*np.array([1.,1.,0.]),atol=2.e-7)
    np.testing.assert_allclose(model.body('learner_wrist_camera').pos,[.006,.054,-.035])
    assert model.camera('tt19_wrist').fovy[0]==124.


def capture():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    from scripts.experimental import tt1064_clear_grasp as grasp, tt1060_bounce_world as env
    frames = []
    for i,profile in enumerate([{},*transfer.PROFILES]):
        views = []
        for j in range(3):
            with assembly(j):
                w = WristWorld(physics=profile,view='wrist')
            with closing(w):
                check(w.arena.model,j)
                if i:
                    transfer.setup_camera(w,transfer.v.rotation(i-1))
                w.reset(31567000+i)
                views.append(w.rgb()['wrist'])
                assert w.ticks==0
        frames.append(views)
    np.savez_compressed(DATA,rgb=frames)
    paths = [PLAN,DATA,Path(__file__),*(Path(k.__file__) for k in (transfer,grasp,grasp.body,env))]
    _write(ROOT/'capture.json',dict(cpu=process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in paths}))


if __name__=='__main__':
    capture()
