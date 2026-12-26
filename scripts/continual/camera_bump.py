"""CL1146. Test continual calibration during an unannounced camera rotation."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import learn_vertical as run
from .learn_vertical import source,fit,play,desk,old

ROOT = Path('artifacts/cl1146_camera_bump')
ROLES = ('none','once','latest')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def offers(g):
    for (key,level,angle,j),place,wrist,offset in source.offers(g):
        key = dict(key,seed=114601+9*g+j)
        yield (key,level,angle,j),place,wrist,offset


def rotate(lens,degrees):
    a = np.deg2rad(degrees)
    c,s = np.cos(a),np.sin(a)
    x,y,z = lens.axes
    return replace(lens,axes=np.stack([c*x+s*y,-s*x+c*y,z]))


@contextmanager
def roll_scene(angle):
    original = play.view
    @contextmanager
    def view(*args):
        with original(*args):
            base = play.sim.motor.prior
            maker = base.rig_for
            def rig_for(*params):
                rig,sensor = maker(*params)
                class Shifted(type(rig)):
                    def table(self):
                        return rotate(super().table(),angle)
                return Shifted(**vars(rig)),sensor
            with patch.object(base,'rig_for',rig_for):
                yield
    with patch.object(play,'view',view):
        yield


class Calibration(fit.Memory):
    def __init__(self,role):
        super().__init__()
        self.role = role

    def observe(self,history):
        cue = fit.slope(history)
        if cue and (self.role=='latest' or (self.role=='once' and not self.n)):
            self.n += 1
            self.roll = float(np.clip(self.roll+cue['angle'],-15,15))
        return cue


class Memory(run.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.vertical = Calibration(role)


@contextmanager
def episode(engine,g,item,last,learner):
    j = item[0][3]
    angle = (14.,-14.,-14.,14.)[g] if 2<=j<=5 else 0.
    with roll_scene(angle),run.episode(engine,g,item,last,learner) as out:
        yield out


@contextmanager
def setup(g):
    with run.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,offers=offers,
                                      Calibration=Memory,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
