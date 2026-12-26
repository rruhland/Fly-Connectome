"""CL1321. Learn repeatable landing error after removing observed tool orientation."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import sliding_switch as prior,desk_landmarks as lens
from .sliding_switch import play,player,desk,camera_carry,changing_clock,LEVEL,level,INITIAL,weights

ROOT = Path('artifacts/cl1321_landing_bias')
ROLES = ('online','geometry','nearest')
FIRST = 132101
HEIGHTS = ((263,252,279,233,268,244,284,255,233),(242,259,276,260,240,249,251,270,267),
           (257,273,232,269,260,288,255,272,262),(248,268,252,258,239,259,273,235,244))
ANGLES = ((-3.2,3.4),(3.5,-3.3),(-3.8,3.7),(3.9,-3.6))


def path(g):
    return ROOT/f'part-{g}.json.gz'


def spin(seed):
    g,j = divmod(seed-FIRST,9)
    rng = np.random.default_rng(1321000+seed)
    sign = 1 if g>=2 and 3<=j<=5 else -1
    return np.r_[sign*rng.uniform(14.,27.),rng.uniform(-5.,5.,2)]


def offers(g):
    rng = np.random.default_rng(1321000+g)
    offset = rng.uniform(-1.1,1.1)
    dy,dz,pitch = rng.uniform(-.008,.008),rng.uniform(-.006,.006),rng.uniform(-1.5,1.5)
    for j in range(9):
        angle = ANGLES[g][int(3<=j<=5)]
        y,z = play.pivot.fit.displacement(angle-offset,.099)
        wrist = ((g+2)%4,y+dy,z+dz,pitch)
        key = dict(seed=FIRST+9*g+j,sign=(-1,1,-1,1)[g],flex=True,
                   mode='slow' if g in (0,3) else 'roll',swap=False)
        yield (key,level(g,j),angle,j),((7-g)%4,23210+g),wrist,offset


def lesson(pair,pitch,visual):
    if not pair or pitch is None or visual is None or pair['interval_ms']<=0:
        return None
    speed = 20*pair['drift_r']/pair['interval_ms']
    return float(np.rad2deg(speed/3.)-pitch-visual)


def bias(history):
    known = [x for x in history if x is not None]
    return float(np.clip(sum(known)/(1+len(known)),-3.,3.))


@contextmanager
def setup(g):
    with (patch.multiple(prior,FIRST=FIRST,HEIGHTS=HEIGHTS,ANGLES=ANGLES,spin=spin,offers=offers),
          prior.setup(g)):
        original = play.throw.learn
        pair = None

        def observe(detections,slope):
            nonlocal pair
            pair = lens.sim_landmarks(detections)
            return original(detections,slope)

        class Memory(play.Calibration):
            def __init__(self,name):
                super().__init__('online')
                self.history = []
                self.name = name

            def read(self,x):
                if self.name=='nearest':
                    return super().read(x)
                with patch.object(self,'role','anchor'):
                    cue = super().read(x)
                shift = bias(self.history) if self.name=='online' else 0.
                return dict(cue,visual=cue['estimate'],bias=shift,estimate=cue['estimate']+shift)

            def update(self,x,cue,outcome,origin):
                if self.name=='online' and cue['method']=='relative':
                    self.history.append(lesson(pair,self.observed,cue['visual']))
                super().update(x,cue,outcome,origin)

        with (patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory),
              patch.object(play.throw,'learn',observe)):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
