"""CL1147. Image rotation estimated from the first public side frame of each offer."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import camera_bump as prior,blade_roll as fit
from .camera_bump import play,desk,old
from .learn_vertical import panel

ROOT = Path('artifacts/cl1147_blade_roll')
ROLES = ('blade','pitch','adapt')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.source.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.view = fit.Memory(role)


@contextmanager
def observe(engine,g,item,last,learner):
    import cv2
    history,records = [],[]
    sensor = play.sim.motor.shaft_view
    class Side(sensor.Shaft):
        def observe(self,mark,packet):
            super().observe(mark,packet)
            history.append(mark)
    with (patch.object(sensor,'Shaft',Side),
          panel.episode(engine,g,item,last,learner) as out):
        header = out[0]
        q = header['prefix']['prep'][-1]['encoder']
        mount = header['cue']['estimate']
        original = panel.optics.Stream.image
        def rotated(self,stamp,sample):
            image = original(self,stamp,sample)
            if self.wrist:
                return image
            if not records:
                raw = fit.observe(image)
                decision = learner.view.start(raw,q,mount)
                records.append(dict(stamp=stamp,raw=raw,bias=learner.view.bias,n=learner.view.n,**decision))
            angle = records[0]['angle']
            if not angle:
                return image
            h,w = image.shape[:2]
            matrix = cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),angle,1.)
            return cv2.warpAffine(image,matrix,(w,h),borderMode=cv2.BORDER_REPLICATE)
        with patch.object(panel.optics.Stream,'image',rotated):
            yield out
        if records:
            decision, = records
            header.update(leveling=decision,fall=learner.view.learn(decision,history))


@contextmanager
def episode(engine,g,item,last,learner):
    j = item[0][3]
    shift = (14.,-14.,-14.,14.)[g] if 2<=j<=5 else 0.
    with prior.roll_scene(shift),observe(engine,g,item,last,learner) as out:
        yield out


@contextmanager
def setup(g):
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
