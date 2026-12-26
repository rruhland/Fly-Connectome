"""CL1164. Reproduce shorter first flights in continuous visual play."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import drop_switch as template
from .drop_switch import previous,play,desk,prior

ROOT = Path('artifacts/cl1164_short_margin')
ROLES = ('wide','startup')
SIDE = (32,53,44,38)
WRIST = (52,35,59,41)
TOOLS = dict(a=[(13.,3.1,.48),(32.,5.1,.19)],b=[(18.,3.9,.46),(36.,7.9,.23)],
             c=[(11.,2.5,.56),(24.,6.7,.2)],d=[(15.,3.2,.44),(32.,6.8,.27)])
LEVEL = (.50,.57,.62,.77)
ORDER = ('0132','1203','2310','3021')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def height(g,j):
    return .218 if (g+j)%2==0 else .258


def offers(g):
    rng = np.random.default_rng(1164000+g)
    offset = rng.uniform(-1.,1.)
    angle = (4.7,6.3,5.6,3.8)[g]
    y,z = play.pivot.fit.displacement(angle-offset,.102)
    wrist = ((g+3)%4,y+rng.uniform(-.009,.009),z+rng.uniform(-.007,.007),rng.uniform(-1.8,1.8))
    for j in range(9):
        key = dict(seed=116401+9*g+j,sign=(-1,1,1,-1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        level = None if j==8 else LEVEL[int(ORDER[g][j//2])]
        yield (key,level,angle,j),((2-g)%4,21640+g),wrist,offset


class Memory(previous.Memory):
    def __init__(self,role):
        super().__init__('wide')
        if role=='startup':
            self.method = 'startup'


@contextmanager
def setup(g):
    scene = play.sim.play.desk
    with previous.setup(g):
        original = play.view
        @contextmanager
        def view(*args):
            with original(*args):
                sensor = play.sim.motor.prior
                build = sensor.rig_for
                def rig_for(*args):
                    rig,camera = build(*args)
                    return rig,replace(camera,age=SIDE[g]*.001)
                with patch.object(sensor,'rig_for',rig_for):
                    yield
        class Drop(scene.World):
            def __init__(self,rig,seed,kind):
                super().__init__(rig,seed,kind)
                j = seed-116401-9*g
                assert 0<=j<=8
                self.start[2] = height(g,j)
                self.ball[:] = self.start
                self.velocity[1] += .065+(.060,.075,.025,.045)[g]
        with (patch.object(scene,'World',Drop),patch.object(prior,'shift',lambda g,j:(5.,-6.,-3.,7.)[g]),
              patch.object(prior.old.prior.clocks,'AGES',WRIST),
              patch.object(prior.old.tools.blades,'BLADES',TOOLS),
              patch.multiple(play,ROOT=ROOT,ROLES=ROLES,view=view,offers=offers,Calibration=Memory)):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
