"""CL1201. Simulate the one-time external camera advice from a saved image."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import frame_play as prior,frame_fit_score as fit
from .frame_play import play,desk,framing

ROOT = Path('artifacts/cl1201_distance_play')
ROLES = ('fit','startup')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    original = prior.camera
    back = None
    def initial(g,rig,sensor,role):
        nonlocal back
        blade = framing.optics.Frame(None,np.zeros(3),framing.unseen_mount.rotation(prior.ANGLES[g][0]))
        image = framing.still(original(rig,prior.TILT[g]),sensor,1199800+g,blade)
        guide = fit.tool.fit(image)
        amount = guide['back_mm'] or 0.
        back = float(amount*np.random.default_rng(1201000+g).uniform(.88,1.12))
        return dict(guide=guide,applied=framing.applied(guide,'guided',prior.scatter(g)),
                    before=fit.tool.angle.guide(image),back=back)
    def camera(rig,angle):
        assert back is not None
        # Capture the distance for this rig. Tilt about image x after translation.
        mm = back
        delta = angle-prior.TILT[g]
        base = original(rig,prior.TILT[g])
        class External(type(base)):
            def table(self):
                return fit.moved(super().table(),mm,delta)
        return External(**vars(base))
    with (prior.setup(g),patch.multiple(prior,initial=initial,camera=camera),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES)):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
