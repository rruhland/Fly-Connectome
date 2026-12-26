"""CL1145. Continual external camera leveling, observed images only."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import clear_desk as source,fall_vertical as fit
from .clear_desk import panel,play,desk,old

ROOT = Path('artifacts/cl1145_learn_vertical')
ROLES = ('update','once')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(source.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.vertical = fit.Memory(once=role=='once')


@contextmanager
def episode(engine,g,item,last,learner):
    import cv2
    history = []
    bank = learner.vertical
    roll = bank.roll
    sensor = play.sim.motor.shaft_view
    original = panel.optics.Stream.image
    def rotated(self,*args,**kwargs):
        image = original(self,*args,**kwargs)
        if self.wrist or not roll:
            return image
        h,w = image.shape[:2]
        transform = cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),roll,1.)
        return cv2.warpAffine(image,transform,(w,h),borderMode=cv2.BORDER_REPLICATE)
    class Side(sensor.Shaft):
        def observe(self,mark,packet):
            super().observe(mark,packet)
            history.append(mark)
    with (patch.object(panel.optics.Stream,'image',rotated),patch.object(sensor,'Shaft',Side),
          panel.episode(engine,g,item,last,learner) as out):
        out[0].update(roll_before=roll,previous_falls=bank.n)
        yield out
    out[0].update(fall=bank.observe(history))


@contextmanager
def setup(g):
    with source.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
