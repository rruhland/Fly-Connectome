"""CL1197. Adjust the external lens once, preserving every offered release."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import hand_prompt as prior
from .hand_prompt import play,desk

ROOT = Path('artifacts/cl1197_side_aim')
ROLES = ('unassisted',)


def path(g):
    return ROOT/f'part-{g}.json.gz'


def aim(lens):
    x,y,z = lens.axes
    a = np.deg2rad(5.)
    s,c = np.sin(a),np.cos(a)
    return replace(lens,axes=np.stack((x,c*y+s*z,c*z-s*y)))


@contextmanager
def setup(g):
    with prior.setup(g):
        previous = play.view
        @contextmanager
        def view(*args):
            with previous(*args):
                source = play.sim.motor.prior
                original = source.rig_for
                def make(*params):
                    rig,sensor = original(*params)
                    class Raised(type(rig)):
                        def table(self):
                            return aim(super().table())
                    return Raised(**vars(rig)),sensor
                with patch.object(source,'rig_for',make):
                    yield
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,view=view):
            yield


if __name__=='__main__':
    with setup(int(sys.argv[1])):
        play.generate(int(sys.argv[1]))
