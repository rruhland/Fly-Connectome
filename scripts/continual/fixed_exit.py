"""CL1139. Update pitch from motion in a stationary external image."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import exit_transfer as old, exit_frame as camera
from .exit_transfer import play,desk

ROOT = Path('artifacts/cl1139_fixed_exit')
ROLES = ('fixed','single')


def path(g):
    return ROOT/f'part-{g}.json.gz'


def measurement(history):
    result = camera.estimate(dict(seed=0,detections=history))
    return dict(speed=result['pred']['fixed']/1000) if result else None


@contextmanager
def episode(engine,g,item,last,learner):
    sensor = play.sim.motor.shaft_view
    history = []
    correction = learner.correction()
    class Side(sensor.Shaft):
        def observe(self,mark,packet):
            super().observe(mark,packet)
            history.append(mark)
    def send(header,sample):
        if header and not header.get('pause'):
            header = dict(header,exitCorrection=correction)
        return engine(header,sample)
    with patch.object(sensor,'Shaft',Side),old.old.episode(send,g,item,last,learner) as result:
        result[0].update(exit_correction=correction)
        yield result
    learner.learn(measurement(history))


@contextmanager
def setup(g):
    def make(role):
        return old.Memory(dict(fixed='online',single='first')[role])
    with old.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=make,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
