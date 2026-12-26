"""CL1119. Give the motor the optical forecast as soon as the release is verified."""
from contextlib import contextmanager
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

from . import return_spot as spot, drifting_desk as desk
from .drifting_desk import play,prior,source

ROOT = Path('artifacts/cl1119_spot_control')
ROLES = ('online','first')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('carry')
        self.mode = role
        self.history = spot.History()


@contextmanager
def episode(engine,g,item,last,learner):
    camera = play.sim.motor.shaft_view
    drop = spot.Drop(learner.history)

    class Side(camera.Shaft):
        def __init__(self):
            super().__init__()
            self.held = []
            self.begin = None

        def observe(self,mark,packet):
            super().observe(mark,packet)
            gate,ball,face = mark['gate'],mark['ball'],mark['face']
            if self.begin is None:
                if not gate['verified']:
                    if len(self.held)<5:
                        if ball and face:
                            self.held.append(ball[2])
                        else:
                            self.held.clear()
                    return
                self.begin = gate['read']
            if len(self.held)<5 or median(self.held)<=0:
                return
            gap = dx = None
            if ball and face:
                radius = median(self.held)
                gap,dx = (face[1]-ball[1])/radius,(ball[0]-face[0])/radius
            drop.observe(1000*(gate['read']-self.begin),1000*(gate['stamp']-self.begin),gap,dx)

    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,law='carry')
        if sample is not None:
            x = drop.result.get('forecast',{}).get(learner.mode) if sample['allowed'] and drop.result['n'] else None
            sample = dict(sample,spot=x)
        return engine(header,sample)
    with patch.object(camera,'Shaft',Side),prior.episode(send,g,item,last,learner) as result:
        yield result
        result[0]['opticalReturn'] = drop.result


@contextmanager
def setup():
    with (desk.setup(),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='spot_control',
                                      Calibration=Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
