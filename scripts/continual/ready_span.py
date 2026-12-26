"""CL1181. Allow an additional second to align the paddle on the same estimate."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import frame_age as panel, camera_carry
from .frame_age import play,desk

ROOT = Path('artifacts/cl1181_ready_span')
ROLES = ('align','wait','anchor')
original = camera_carry.ORIGINAL


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.drive = role!='wait'


def advance(world,ticks):
    # Preserve all mechanics and the same release-relative image timestamps.
    # The earlier calibration and empty observation have already finished.
    assert world.times[-1]==-1.5 and len(ticks)==30
    world.times = [t-1. for t in world.times]
    for i,t in enumerate(ticks,-75):
        world.advance(i,t['steps'])
    assert world.times[-1]==-1.5


@contextmanager
def episode(engine,g,item,last,learner):
    view = play.empty_observation
    scenes,extra = [],[]
    def observe(w,*args):
        scenes.append(w)
        return view(w,*args)
    def send(header,sample):
        out = engine(header,sample)
        if header and not header.get('pause'):
            w, = scenes
            assert len(out['prep'])==60
            first = out['prep'][:30]
            advance(w,first)
            extra.extend({k:v for k,v in t.items() if k!='steps'} for t in first)
            return dict(out,prep=out['prep'][30:])
        return out
    with patch.object(play,'empty_observation',observe),original(send,g,item,last,learner) as out:
        assert len(extra)==30
        out[0]['prefix']['prep'][:0] = extra
        yield out


@contextmanager
def setup(g):
    with (panel.setup(g),patch.object(camera_carry,'ORIGINAL',episode),
          patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='ready_span',Calibration=Memory)):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
