"""CL1140. Matched simulated wall changes, with untouched release checks."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import exit_transfer as old,separation,scene_vertical
from .exit_transfer import play,desk

ROOT = Path('artifacts/cl1140_desk_visibility')
ROLES = ('original','light','blue')
COLORS = {'light':(228,228,228),'blue':(155,99,71)}
optics = play.sim.play.desk.optics
original = scene_vertical.wall
observe = separation.Clearance.observe


def path(g):
    return ROOT/f'part-{g}.json.gz'


def wall(camera,room,role):
    image = original(camera,room)
    if role in COLORS:
        image[:413] = COLORS[role]
    return image


class Memory(old.Memory):
    def __init__(self,role):
        super().__init__('zero')
        self.wall = role


def record(stream):
    def capture(self,row,wrist,now):
        last = self.lock
        state = observe(self,row,wrist,now)
        lock = self.lock is not last
        frame = dict(read=now,stamp=row['stamp'],wrist=wrist['stamp'] if wrist else None,
                     renewed=lock,valid=[bool(t.valid) for t in self.tips])
        if lock:
            frame.update(point=list(map(float,self.lock)),
                         contrast=[float(getattr(t,'contrast',0)) for t in self.tips],
                         origin=[float(t.origin) if t.valid else None for t in self.tips])
        stream.append(frame)
        return state
    return capture


@contextmanager
def episode(engine,g,item,last,learner):
    records = []
    calls = []
    def scene(camera,room):
        calls.append(room)
        return wall(camera,room,learner.wall)
    with (patch.object(scene_vertical,'wall',scene),
          patch.object(separation.Clearance,'observe',record(records)),
          old.run.episode(engine,g,item,last,learner) as out):
        yield out
        # Replay supplies archived detections. Only a render runs the edge detector.
        if records:
            assert calls and len(records)>=10
            out[0]['visibility'] = records


@contextmanager
def setup(g):
    with old.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
