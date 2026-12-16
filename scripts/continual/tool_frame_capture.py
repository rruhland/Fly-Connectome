"""CL373. Evaluate the same motor against a rebuilt tool in native dynamics."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from . import lesson_repeat as capture
from .lesson_repeat import actor,blade,digest,_read,_write

ROOT = Path('artifacts/cl373_tool_frame')
MOUNTS = ((0.,.10),(0.,-.10),(.075,-.075),(-.075,.075))
ROLLS = tuple(m[0] for m in MOUNTS)


def rotation(roll,tilt):
    return Rotation.from_euler('ZY',[np.pi/4+roll,np.pi/2-tilt])


@contextmanager
def fixture(mount):
    from scripts.experimental import tt19_so101 as robot
    original = robot._paddle
    roll,tilt = mount
    def install(document,*args,**kwargs):
        original(document,*args,**kwargs)
        np.testing.assert_allclose(robot._BLADE_TWIST,np.pi/4+roll)
        geom = document.find(".//geom[@name='learner_racket']")
        geom.set('quat',robot._vector(np.roll(rotation(roll,tilt).as_quat(),1)))
    def verify(model,angle):
        assert angle==roll
        blade = model.geom('learner_racket')
        np.testing.assert_allclose(blade.pos,[0.,0.,-.092])
        n = Rotation.from_quat(np.roll(blade.quat,-1)).as_matrix()[:,2]
        yaw = np.pi/4+roll
        np.testing.assert_allclose(n,[np.cos(yaw)*np.cos(tilt),np.sin(yaw)*np.cos(tilt),np.sin(tilt)],atol=2.e-7)
        p = model.body('learner_paddle')
        np.testing.assert_allclose(p.mass,[.115])
        return dict(normal=n.tolist(),inertia_quat=p.iquat.tolist(),inertia=p.inertia.tolist())
    with patch.object(robot,'_paddle',install),patch.object(blade,'check_model',verify):
        yield


def design(files):
    deck = actor.game.deck_for(files)
    files.update((Path(__file__),Path(capture.__file__)))
    return [(r,deck['shots'][str(r['id'])],(-1,1)[i%2]) for i,r in enumerate(deck['assessment'][:16])]


if __name__=='__main__':
    slot = int(sys.argv[1])
    sys.setrecursionlimit(6000)
    with fixture(MOUNTS[slot]),patch.multiple(capture,ROOT=ROOT,ANGLES=ROLLS,design=design):
        capture.run(slot)
