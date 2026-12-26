"""CL1188. Vary the height of the hand while retaining the CL1186 player."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import grip_pose_play as prior
from .grip_pose_play import play,desk

ROOT = Path('artifacts/cl1188_release_span')
SHIFTS = dict(lower=-.060,higher=.060)
ROLES = tuple(SHIFTS)


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__('measured')
        self.hand_delta = SHIFTS[role]


@contextmanager
def setup(g):
    with prior.setup(g):
        scene = play.sim.play.desk
        original = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            class Drop(scene.World):
                def __init__(self,rig,seed,kind):
                    super().__init__(rig,seed,kind)
                    self.start[2] += learner.hand_delta
                    self.ball[:] = self.start
                    assert self.frames[0].ball[2]==self.start[2]
            with patch.object(scene,'World',Drop),original(engine,g,item,last,learner) as out:
                yield out
                world, = out[2]
                expected = (.232 if (g+item[0][3])%2 else .259)+learner.hand_delta
                assert abs(world.start[2]-expected)<1.e-9
                out[0]['release_z'] = world.start[2]
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
